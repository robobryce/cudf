/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/optimized_unbounded_window.hpp"
#include "detail/range_utils.cuh"
#include "detail/range_window_bounds.hpp"
#include "detail/rolling.cuh"
#include "detail/rolling_udf.cuh"
#include "detail/rolling_utils.cuh"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/groupby/sort_helper.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/rolling.hpp>
#include <cudf/rolling/range_window_bounds.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/wrappers/durations.hpp>
#include <cudf/wrappers/timestamps.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/block/block_load.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/functional>
#include <cuda/std/algorithm>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/scan.h>

#include <vector>

namespace cudf {

namespace detail {

namespace {

template <int block_size>
CUDF_KERNEL void grouped_prefix_sum_rolling_kernel(int64_t const* __restrict__ prefix_sums,
                                                   size_type const* __restrict__ group_labels,
                                                   size_type const* __restrict__ group_offsets,
                                                   mutable_column_device_view output,
                                                   size_type* __restrict__ output_valid_count,
                                                   size_type num_rows,
                                                   size_type preceding_window,
                                                   size_type min_periods)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;

  size_type warp_valid_count{0};

  auto active_threads = __ballot_sync(0xffff'ffffu, i < num_rows);
  while (i < num_rows) {
    auto const row         = static_cast<size_type>(i);
    auto const group_label = group_labels[row];
    auto const group_start = group_offsets[group_label];
    auto const start       = cuda::std::max(group_start, row - preceding_window + 1);
    auto const count       = row - start + 1;
    bool const is_valid    = count >= min_periods;

    if (is_valid) {
      auto const prior_sum = start > 0 ? prefix_sums[start - 1] : int64_t{0};
      output.element<int64_t>(row) = prefix_sums[row] - prior_sum;
    }

    cudf::bitmask_type const result_mask{__ballot_sync(active_threads, is_valid)};
    if (0 == threadIdx.x % cudf::detail::warp_size) {
      output.set_mask_word(cudf::word_index(row), result_mask);
      warp_valid_count += __popc(result_mask);
    }

    i += stride;
    active_threads = __ballot_sync(active_threads, i < num_rows);
  }

  auto const block_valid_count =
    cudf::detail::single_lane_block_sum_reduce<block_size, 0>(warp_valid_count);
  if (threadIdx.x == 0) { atomicAdd(output_valid_count, block_valid_count); }
}

template <int block_size>
CUDF_KERNEL void grouped_prefix_sum_rolling_all_valid_offsets_kernel(
  int64_t const* __restrict__ prefix_sums,
  size_type const* __restrict__ group_offsets,
  int64_t* __restrict__ output,
  size_type num_groups,
  size_type blocks_per_group,
  size_type preceding_window)
{
  auto const group = static_cast<size_type>(blockIdx.x / blocks_per_group);
  if (group >= num_groups) { return; }

  auto const block_in_group = static_cast<size_type>(blockIdx.x) - group * blocks_per_group;
  auto const group_start    = group_offsets[group];
  auto const group_end      = group_offsets[group + 1];
  auto row = group_start + block_in_group * block_size + static_cast<size_type>(threadIdx.x);
  auto const stride = blocks_per_group * block_size;

  while (row < group_end) {
    auto const start     = cuda::std::max(group_start, row - preceding_window + 1);
    auto const prior_sum = start > 0 ? prefix_sums[start - 1] : int64_t{0};
    output[row]          = prefix_sums[row] - prior_sum;

    row += stride;
  }
}

struct group_bound {
  size_type start;
  size_type end;
};

template <typename InputType, typename OutputType, int block_size, int items_per_thread>
CUDF_KERNEL void sorted_int32_grouped_trailing_sum_tiled_scan_kernel(
  InputType const* __restrict__ input,
  group_bound const* __restrict__ group_bounds,
  size_type const* __restrict__ group_tile_offsets,
  OutputType* __restrict__ output,
  size_type num_groups,
  size_type preceding_window)
{
  using BlockLoad   = cub::BlockLoad<InputType,
                                   block_size,
                                   items_per_thread,
                                   cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using BlockReduce = cub::BlockReduce<OutputType, block_size>;
  using BlockScan   = cub::BlockScan<OutputType, block_size>;
  using BlockStore  = cub::BlockStore<OutputType,
                                     block_size,
                                     items_per_thread,
                                     cub::BLOCK_STORE_WARP_TRANSPOSE>;

  __shared__ union {
    typename BlockLoad::TempStorage load;
    typename BlockReduce::TempStorage reduce;
    typename BlockScan::TempStorage scan;
    typename BlockStore::TempStorage store;
  } temp_storage;

  auto const block_tile = static_cast<size_type>(blockIdx.x);

  size_type lo{0};
  size_type hi = num_groups;
  while (lo + 1 < hi) {
    auto const mid = lo + (hi - lo) / 2;
    if (group_tile_offsets[mid] <= block_tile) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  auto const bounds         = group_bounds[lo];
  auto constexpr tile_size  = block_size * items_per_thread;
  auto const block_in_group = block_tile - group_tile_offsets[lo];
  auto const tile_start     = bounds.start + block_in_group * tile_size;
  if (tile_start >= bounds.end) { return; }

  auto const valid_items =
    static_cast<int>(cuda::std::min(static_cast<size_type>(tile_size), bounds.end - tile_start));
  auto const group_relative_start = tile_start - bounds.start;
  auto const carry_begin = tile_start - cuda::std::min(preceding_window, group_relative_start);

  OutputType thread_carry{0};
  for (auto idx = carry_begin + static_cast<size_type>(threadIdx.x); idx < tile_start;
       idx += block_size) {
    thread_carry += static_cast<OutputType>(input[idx]);
  }
  auto const carry = BlockReduce(temp_storage.reduce).Sum(thread_carry);
  __syncthreads();

  InputType add_items[items_per_thread];
  InputType drop_items[items_per_thread];
  BlockLoad(temp_storage.load).Load(input + tile_start, add_items, valid_items, InputType{0});
  __syncthreads();

  if (group_relative_start >= preceding_window) {
    BlockLoad(temp_storage.load)
      .Load(input + tile_start - preceding_window, drop_items, valid_items, InputType{0});
    __syncthreads();
  } else if (group_relative_start + valid_items <= preceding_window) {
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
      drop_items[item] = InputType{0};
    }
  } else {
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
      auto const row =
        tile_start + static_cast<size_type>(threadIdx.x * items_per_thread + item);
      drop_items[item] = row < bounds.end && row >= bounds.start + preceding_window
                           ? input[row - preceding_window]
                           : InputType{0};
    }
  }

  OutputType scan_items[items_per_thread];
#pragma unroll
  for (int item = 0; item < items_per_thread; ++item) {
    scan_items[item] = static_cast<OutputType>(add_items[item]) -
                       static_cast<OutputType>(drop_items[item]);
  }

  BlockScan(temp_storage.scan).InclusiveSum(scan_items, scan_items);
  __syncthreads();

#pragma unroll
  for (int item = 0; item < items_per_thread; ++item) {
    scan_items[item] += carry;
  }

  BlockStore(temp_storage.store).Store(output + tile_start, scan_items, valid_items);
}

constexpr uint64_t grouped_delta_scan_sum_bias = uint64_t{1} << 62;

__host__ __device__ uint64_t pack_grouped_delta_scan_state(int64_t sum,
                                                           bool contains_segment_start)
{
  auto const biased_sum =
    static_cast<uint64_t>(sum + static_cast<int64_t>(grouped_delta_scan_sum_bias));
  return (biased_sum << 1) | static_cast<uint64_t>(contains_segment_start);
}

__host__ __device__ int64_t unpack_grouped_delta_scan_sum(uint64_t state)
{
  return static_cast<int64_t>(state >> 1) -
         static_cast<int64_t>(grouped_delta_scan_sum_bias);
}

__host__ __device__ bool unpack_grouped_delta_scan_flag(uint64_t state)
{
  return (state & uint64_t{1}) != uint64_t{0};
}

struct sorted_int32_grouped_delta_sum {
  int32_t const* input;
  int32_t const* keys;
  size_type preceding_window;

  __device__ uint64_t operator()(size_type i) const
  {
    auto const key    = keys[i];
    auto const addend = static_cast<int64_t>(input[i]);
    auto const drop =
      i >= preceding_window && key == keys[i - preceding_window]
        ? static_cast<int64_t>(input[i - preceding_window])
        : int64_t{0};
    return pack_grouped_delta_scan_state(addend - drop, i == 0 || key != keys[i - 1]);
  }
};

struct grouped_delta_scan_op {
  __host__ __device__ uint64_t operator()(uint64_t left, uint64_t right) const
  {
    auto const right_contains_segment_start = unpack_grouped_delta_scan_flag(right);
    auto const sum = right_contains_segment_start
                       ? unpack_grouped_delta_scan_sum(right)
                       : unpack_grouped_delta_scan_sum(left) + unpack_grouped_delta_scan_sum(right);
    return pack_grouped_delta_scan_state(
      sum, unpack_grouped_delta_scan_flag(left) || right_contains_segment_start);
  }
};

struct grouped_delta_scan_output {
  __host__ __device__ int64_t operator()(uint64_t state) const
  {
    return unpack_grouped_delta_scan_sum(state);
  }
};

void sorted_int32_grouped_delta_scan(column_view const& input,
                                     column_view const& group_keys,
                                     size_type preceding_window,
                                     int64_t* output,
                                     rmm::cuda_stream_view stream)
{
  auto const state_begin = cudf::detail::make_counting_transform_iterator(
    size_type{0},
    sorted_int32_grouped_delta_sum{
      input.begin<int32_t>(), group_keys.begin<int32_t>(), preceding_window});
  auto const output_begin =
    thrust::make_transform_output_iterator(output, grouped_delta_scan_output{});

  void* temp_storage             = nullptr;
  std::size_t temp_storage_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceScan::InclusiveScan(temp_storage,
                                              temp_storage_bytes,
                                              state_begin,
                                              output_begin,
                                              grouped_delta_scan_op{},
                                              input.size(),
                                              stream.value()));

  auto temp =
    rmm::device_buffer{temp_storage_bytes, stream, cudf::get_current_device_resource_ref()};
  CUDF_CUDA_TRY(cub::DeviceScan::InclusiveScan(temp.data(),
                                              temp_storage_bytes,
                                              state_begin,
                                              output_begin,
                                              grouped_delta_scan_op{},
                                              input.size(),
                                              stream.value()));
}

template <int block_size>
CUDF_KERNEL void grouped_prefix_sum_rolling_all_valid_bounds_kernel(
  int64_t const* __restrict__ prefix_sums,
  group_bound const* __restrict__ group_bounds,
  int64_t* __restrict__ output,
  size_type num_groups,
  size_type blocks_per_group,
  size_type preceding_window)
{
  auto const group = static_cast<size_type>(blockIdx.x / blocks_per_group);
  if (group >= num_groups) { return; }

  auto const block_in_group = static_cast<size_type>(blockIdx.x) - group * blocks_per_group;
  auto const bounds         = group_bounds[group];
  auto row = bounds.start + block_in_group * block_size + static_cast<size_type>(threadIdx.x);
  auto const stride = blocks_per_group * block_size;

  while (row < bounds.end) {
    auto const start     = cuda::std::max(bounds.start, row - preceding_window + 1);
    auto const prior_sum = start > 0 ? prefix_sums[start - 1] : int64_t{0};
    output[row]          = prefix_sums[row] - prior_sum;

    row += stride;
  }
}

template <int block_size>
CUDF_KERNEL void sorted_int32_group_bounds_kernel(int32_t const* __restrict__ keys,
                                                  size_type num_rows,
                                                  group_bound* __restrict__ group_bounds,
                                                  size_type max_groups,
                                                  size_type* __restrict__ num_groups,
                                                  bool* __restrict__ overflow)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;

  while (i < num_rows) {
    auto const row = static_cast<size_type>(i);
    if (row == 0 || keys[row] != keys[row - 1]) {
      auto const slot = atomicAdd(num_groups, size_type{1});
      if (slot < max_groups) {
        auto const group_end = static_cast<size_type>(cuda::std::distance(
          keys,
          thrust::upper_bound(
            thrust::seq, keys + row + 1, keys + num_rows, keys[row], cuda::std::less<int32_t>{})));
        group_bounds[slot] = group_bound{row, group_end};
      } else {
        *overflow = true;
      }
    }
    i += stride;
  }
}

bool can_use_grouped_prefix_sum(column_view const& input,
                                column_view const& default_outputs,
                                size_type preceding_window,
                                size_type following_window,
                                rolling_aggregation const& aggr)
{
  return aggr.kind == aggregation::SUM && default_outputs.is_empty() && preceding_window > 0 &&
         following_window == 0 && !input.has_nulls() && input.type().id() == type_id::INT32;
}

bool can_use_sorted_int32_group_offsets(table_view const& group_keys)
{
  return group_keys.num_columns() == 1 && group_keys.column(0).type().id() == type_id::INT32 &&
         !group_keys.column(0).has_nulls();
}

struct sorted_int32_group_boundary {
  int32_t const* keys;
  size_type num_rows;

  __device__ bool operator()(size_type i) const
  {
    return i == 0 || i == num_rows || keys[i] != keys[i - 1];
  }
};

cudf::groupby::detail::sort::sort_groupby_helper::index_vector sorted_int32_group_offsets(
  column_view const& keys,
  rmm::cuda_stream_view stream)
{
  CUDF_FUNC_RANGE();

  using index_vector = cudf::groupby::detail::sort::sort_groupby_helper::index_vector;
  auto const boundary_count = keys.size() + 1;
  auto const positions      = thrust::make_counting_iterator<size_type>(0);
  auto const flags          = thrust::make_transform_iterator(
    positions, sorted_int32_group_boundary{keys.begin<int32_t>(), keys.size()});
  auto const num_offsets =
    static_cast<size_type>(thrust::count(rmm::exec_policy_nosync(
                                           stream, cudf::get_current_device_resource_ref()),
                                         flags,
                                         flags + boundary_count,
                                         true));

  auto group_offsets = index_vector(num_offsets, stream);
  thrust::copy_if(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                  positions,
                  positions + boundary_count,
                  flags,
                  group_offsets.begin(),
                  cuda::std::identity{});
  return group_offsets;
}

size_type compute_sorted_int32_group_bounds(column_view const& keys,
                                            rmm::device_uvector<group_bound>& group_bounds,
                                            rmm::cuda_stream_view stream)
{
  if (keys.is_empty()) { return 0; }

  auto num_groups = cudf::detail::device_scalar<size_type>{
    0, stream, cudf::get_current_device_resource_ref()};
  auto overflow =
    cudf::detail::device_scalar<bool>{false, stream, cudf::get_current_device_resource_ref()};

  auto constexpr block_size = 256;
  auto const grid           = cudf::detail::grid_1d(keys.size(), block_size);
  sorted_int32_group_bounds_kernel<block_size>
    <<<grid.num_blocks, block_size, 0, stream.value()>>>(keys.begin<int32_t>(),
                                                         keys.size(),
                                                         group_bounds.data(),
                                                         group_bounds.size(),
                                                         num_groups.data(),
                                                         overflow.data());
  CUDF_CHECK_CUDA(stream.value());

  auto const count = num_groups.value(stream);
  return overflow.value(stream) ? size_type{0} : count;
}

void launch_sorted_int32_grouped_trailing_sum_tiled_scan(
  column_view const& input,
  rmm::device_uvector<group_bound> const& group_bounds,
  size_type num_groups,
  size_type preceding_window,
  int64_t* output,
  rmm::cuda_stream_view stream)
{
  auto constexpr block_size       = 256;
  auto constexpr items_per_thread = 16;
  auto constexpr tile_size        = block_size * items_per_thread;

  std::vector<group_bound> h_group_bounds(num_groups);
  CUDF_CUDA_TRY(cudaMemcpyAsync(h_group_bounds.data(),
                                group_bounds.data(),
                                sizeof(group_bound) * h_group_bounds.size(),
                                cudaMemcpyDeviceToHost,
                                stream.value()));
  stream.synchronize();

  std::vector<size_type> h_group_tile_offsets(num_groups + 1);
  h_group_tile_offsets[0] = 0;
  for (size_type group = 0; group < num_groups; ++group) {
    auto const group_size = h_group_bounds[group].end - h_group_bounds[group].start;
    auto const num_tiles  = (group_size + tile_size - 1) / tile_size;
    h_group_tile_offsets[group + 1] = h_group_tile_offsets[group] + num_tiles;
  }
  auto const total_tiles = h_group_tile_offsets.back();
  if (total_tiles == 0) { return; }

  auto group_tile_offsets = rmm::device_uvector<size_type>{
    h_group_tile_offsets.size(), stream, cudf::get_current_device_resource_ref()};
  CUDF_CUDA_TRY(cudaMemcpyAsync(group_tile_offsets.data(),
                                h_group_tile_offsets.data(),
                                sizeof(size_type) * h_group_tile_offsets.size(),
                                cudaMemcpyHostToDevice,
                                stream.value()));
  stream.synchronize();

  sorted_int32_grouped_trailing_sum_tiled_scan_kernel<int32_t,
                                                      int64_t,
                                                      block_size,
                                                      items_per_thread>
    <<<total_tiles, block_size, 0, stream.value()>>>(
      input.begin<int32_t>(),
      group_bounds.data(),
      group_tile_offsets.data(),
      output,
      num_groups,
      preceding_window);
  CUDF_CHECK_CUDA(stream.value());
}

std::unique_ptr<column> grouped_global_prefix_sum(column_view const& input,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();

  auto prefix_sums = make_fixed_width_column(
    data_type{type_id::INT64}, input.size(), mask_state::UNALLOCATED, stream, mr);
  if (input.is_empty()) { return prefix_sums; }

  auto const input_begin =
    thrust::make_transform_iterator(input.begin<int32_t>(), cudf::detail::cast_fn<int64_t>{});
  auto const output_begin = prefix_sums->mutable_view().data<int64_t>();

  void* temp_storage             = nullptr;
  std::size_t temp_storage_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceScan::InclusiveSum(temp_storage,
                                              temp_storage_bytes,
                                              input_begin,
                                              output_begin,
                                              input.size(),
                                              stream.value()));

  auto temp =
    rmm::device_buffer{temp_storage_bytes, stream, cudf::get_current_device_resource_ref()};
  CUDF_CUDA_TRY(cub::DeviceScan::InclusiveSum(temp.data(),
                                              temp_storage_bytes,
                                              input_begin,
                                              output_begin,
                                              input.size(),
                                              stream.value()));

  return prefix_sums;
}

void launch_grouped_prefix_sum_rolling_all_valid(
  int64_t const* prefix_sums,
  cudf::groupby::detail::sort::sort_groupby_helper::index_vector const& group_offsets,
  int64_t* output,
  size_type num_rows,
  size_type preceding_window,
  rmm::cuda_stream_view stream)
{
  if (num_rows == 0) { return; }

  auto constexpr block_size = 256;
  auto const num_groups     = static_cast<size_type>(group_offsets.size() - 1);
  if (num_groups == 0) { return; }

  auto const rows_per_group_block = num_groups * block_size;
  auto const blocks_per_group = (num_rows + rows_per_group_block - 1) / rows_per_group_block;
  grouped_prefix_sum_rolling_all_valid_offsets_kernel<block_size>
    <<<num_groups * blocks_per_group, block_size, 0, stream.value()>>>(
      prefix_sums, group_offsets.data(), output, num_groups, blocks_per_group, preceding_window);
}

std::unique_ptr<column> grouped_prefix_sum_rolling_window(
  column_view const& input,
  size_type preceding_window,
  size_type min_periods,
  cudf::groupby::detail::sort::sort_groupby_helper::index_vector const& group_offsets,
  cudf::groupby::detail::sort::sort_groupby_helper::index_vector const& group_labels,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  auto prefix_sums = grouped_global_prefix_sum(input, stream, mr);

  auto const all_outputs_valid = min_periods <= 1;
  auto output = make_fixed_width_column(prefix_sums->type(),
                                        input.size(),
                                        all_outputs_valid ? mask_state::ALL_VALID
                                                          : mask_state::UNINITIALIZED,
                                        stream,
                                        mr);

  auto constexpr block_size = 256;
  if (all_outputs_valid) {
    auto const output_view = output->mutable_view();
    launch_grouped_prefix_sum_rolling_all_valid(prefix_sums->view().data<int64_t>(),
                                                group_offsets,
                                                output_view.data<int64_t>(),
                                                input.size(),
                                                preceding_window,
                                                stream);
    return output;
  }

  auto const d_prefix = column_device_view::create(prefix_sums->view(), stream);
  auto const d_output = mutable_column_device_view::create(output->mutable_view(), stream);
  auto d_valid_count =
    cudf::detail::device_scalar<size_type>{0, stream, cudf::get_current_device_resource_ref()};

  auto const grid = cudf::detail::grid_1d(input.size(), block_size);
  grouped_prefix_sum_rolling_kernel<block_size>
    <<<grid.num_blocks, block_size, 0, stream.value()>>>(d_prefix->data<int64_t>(),
                                                         group_labels.data(),
                                                         group_offsets.data(),
                                                         *d_output,
                                                         d_valid_count.data(),
                                                         input.size(),
                                                         preceding_window,
                                                         min_periods);

  auto const valid_count = d_valid_count.value(stream);
  output->set_null_count(output->size() - valid_count);

  return output;
}

std::unique_ptr<column> grouped_prefix_sum_rolling_all_valid_window(
  column_view const& input,
  size_type preceding_window,
  cudf::groupby::detail::sort::sort_groupby_helper::index_vector const& group_offsets,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  auto prefix_sums = grouped_global_prefix_sum(input, stream, mr);
  auto output      = make_fixed_width_column(
    prefix_sums->type(), input.size(), mask_state::ALL_VALID, stream, mr);

  auto const output_view = output->mutable_view();
  launch_grouped_prefix_sum_rolling_all_valid(prefix_sums->view().data<int64_t>(),
                                              group_offsets,
                                              output_view.data<int64_t>(),
                                              input.size(),
                                              preceding_window,
                                              stream);

  return output;
}

std::unique_ptr<column> grouped_prefix_sum_sorted_int32_all_valid_window(
  column_view const& input,
  column_view const& group_keys,
  size_type preceding_window,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  auto output =
    make_fixed_width_column(data_type{type_id::INT64}, input.size(), mask_state::UNINITIALIZED, stream, mr);
  output->set_null_count(0);
  if (input.is_empty()) { return output; }

  constexpr size_type max_fast_groups = 4096;
  auto group_bounds =
    rmm::device_uvector<group_bound>{max_fast_groups, stream, cudf::get_current_device_resource_ref()};
  auto const num_groups  = compute_sorted_int32_group_bounds(group_keys, group_bounds, stream);
  auto const output_view = output->mutable_view();

  if (preceding_window >= 4096) {
    if (num_groups > 0) {
      launch_sorted_int32_grouped_trailing_sum_tiled_scan(
        input, group_bounds, num_groups, preceding_window, output_view.data<int64_t>(), stream);
    } else {
      sorted_int32_grouped_delta_scan(
        input, group_keys, preceding_window, output_view.data<int64_t>(), stream);
    }
    return output;
  }

  if (num_groups > 0) {
    sorted_int32_grouped_delta_scan(
      input, group_keys, preceding_window, output_view.data<int64_t>(), stream);
    return output;
  }

  auto prefix_sums         = grouped_global_prefix_sum(input, stream, mr);
  auto const group_offsets = sorted_int32_group_offsets(group_keys, stream);
  launch_grouped_prefix_sum_rolling_all_valid(prefix_sums->view().data<int64_t>(),
                                              group_offsets,
                                              output_view.data<int64_t>(),
                                              input.size(),
                                              preceding_window,
                                              stream);
  return output;
}

template <typename OutputType, int block_size>
__launch_bounds__(block_size) CUDF_KERNEL
  void range_sum_from_prefix(size_type num_rows,
                             OutputType const* __restrict__ prefix,
                             size_type const* __restrict__ preceding,
                             size_type const* __restrict__ following,
                             mutable_column_device_view output,
                             size_type min_periods,
                             size_type* __restrict__ output_valid_count)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;

  size_type warp_valid_count{0};

  auto active_threads = __ballot_sync(0xffff'ffffu, i < num_rows);
  while (i < num_rows) {
    auto const start = i - preceding[i] + 1;
    auto const end   = i + following[i] + 1;
    auto const count = end - start;

    bool const output_is_valid = count >= min_periods;
    if (output_is_valid) {
      auto const prior = start > 0 ? prefix[start - 1] : OutputType{};
      output.element<OutputType>(i) = prefix[end - 1] - prior;
    }

    cudf::bitmask_type const result_mask{__ballot_sync(active_threads, output_is_valid)};

    if (0 == threadIdx.x % cudf::detail::warp_size) {
      output.set_mask_word(cudf::word_index(i), result_mask);
      warp_valid_count += __popc(result_mask);
    }

    i += stride;
    active_threads = __ballot_sync(active_threads, i < num_rows);
  }

  auto const block_valid_count =
    cudf::detail::single_lane_block_sum_reduce<block_size, 0>(warp_valid_count);

  if (threadIdx.x == 0) { atomicAdd(output_valid_count, block_valid_count); }
}

template <typename OutputType, int block_size>
__launch_bounds__(block_size) CUDF_KERNEL
  void range_sum_from_prefix_all_valid(size_type num_rows,
                                       OutputType const* __restrict__ prefix,
                                       size_type const* __restrict__ preceding,
                                       size_type const* __restrict__ following,
                                       mutable_column_device_view output)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;

  auto active_threads = __ballot_sync(0xffff'ffffu, i < num_rows);
  while (i < num_rows) {
    auto const start = i - preceding[i] + 1;
    auto const end   = i + following[i] + 1;
    auto const prior = start > 0 ? prefix[start - 1] : OutputType{};
    output.element<OutputType>(i) = prefix[end - 1] - prior;

    if (0 == threadIdx.x % cudf::detail::warp_size) {
      output.set_mask_word(cudf::word_index(i), active_threads);
    }

    i += stride;
    active_threads = __ballot_sync(active_threads, i < num_rows);
  }
}

template <typename OrderbyType, typename DeltaType, typename OutputType, int block_size>
__launch_bounds__(block_size) CUDF_KERNEL void range_sum_from_orderby_prefix_all_valid(
  size_type num_rows,
  OutputType const* __restrict__ prefix,
  typename column_device_view::const_iterator<OrderbyType> orderby_begin,
  DeltaType const* __restrict__ preceding_delta,
  DeltaType const* __restrict__ following_delta,
  order sort_order,
  bool following_is_zero,
  mutable_column_device_view output)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;
  auto const groups              = rolling::ungrouped{num_rows};
  auto const preceding =
    rolling::bounded_distance_functor<rolling::ungrouped, OrderbyType, DeltaType, bounded_closed>{
      groups, rolling::direction::PRECEDING, sort_order, orderby_begin, preceding_delta};
  auto const following =
    rolling::bounded_distance_functor<rolling::ungrouped, OrderbyType, DeltaType, bounded_closed>{
      groups, rolling::direction::FOLLOWING, sort_order, orderby_begin, following_delta};

  auto active_threads = __ballot_sync(0xffff'ffffu, i < num_rows);
  while (i < num_rows) {
    auto const following_distance = [&]() {
      if constexpr (!cuda::std::is_floating_point_v<OrderbyType>) {
        if (following_is_zero &&
            (i + 1 >= num_rows || !(orderby_begin[i + 1] == orderby_begin[i]))) {
          return size_type{0};
        }
      }
      return following(i);
    }();
    auto const start = i - preceding(i) + 1;
    auto const end   = i + following_distance + 1;
    auto const prior = start > 0 ? prefix[start - 1] : OutputType{};
    output.element<OutputType>(i) = prefix[end - 1] - prior;

    if (0 == threadIdx.x % cudf::detail::warp_size) {
      output.set_mask_word(cudf::word_index(i), active_threads);
    }

    i += stride;
    active_threads = __ballot_sync(active_threads, i < num_rows);
  }
}

template <typename OrderbyType, typename DeltaType, typename WindowType>
__device__ size_type preceding_distance_exponential(
  size_type i,
  typename column_device_view::const_iterator<OrderbyType> orderby_begin,
  DeltaType const* __restrict__ row_delta,
  order sort_order)
{
  using saturating_sub = rolling::saturating<cuda::std::minus<>>;
  using saturating_add = rolling::saturating<cuda::std::plus<>>;

  auto const offset_value_did_overflow =
    [subtract = sort_order == order::ASCENDING, delta = *row_delta, row_value = orderby_begin[i]]() {
      return subtract ? saturating_sub{}(row_value, delta) : saturating_add{}(row_value, delta);
    }();
  OrderbyType const offset_value = cuda::std::get<0>(offset_value_did_overflow);
  bool const did_overflow        = cuda::std::get<1>(offset_value_did_overflow);

  auto const distance = [&](auto&& cmp) {
    size_type lo{0};
    size_type hi{i + 1};
    size_type step{1};

    while (step <= i) {
      auto const probe = i - step;
      if (cmp(orderby_begin[probe], offset_value)) {
        lo = probe + 1;
        break;
      }

      hi = probe + 1;
      if (probe == 0) { break; }
      step = step > (i / 2) ? i + 1 : step * 2;
    }

    return 1 + cuda::std::distance(
                 thrust::lower_bound(
                   thrust::seq, orderby_begin + lo, orderby_begin + hi, offset_value, cmp),
                 orderby_begin + i);
  };

  if (did_overflow) {
    if (*row_delta > DeltaType{0}) {
      return distance(rolling::comparator_t<OrderbyType, bounded_closed>{sort_order});
    } else {
      return distance(rolling::comparator_t<OrderbyType, bounded_open>{sort_order});
    }
  } else {
    return distance(rolling::comparator_t<OrderbyType, WindowType>{sort_order});
  }
}

template <typename OrderbyType, typename DeltaType>
__device__ size_type preceding_distance_exponential_ascending_closed(
  size_type i,
  typename column_device_view::const_iterator<OrderbyType> orderby_begin,
  DeltaType const* __restrict__ row_delta)
{
  auto const [offset_value, _] =
    rolling::saturating<cuda::std::minus<>>{}(orderby_begin[i], *row_delta);
  rolling::less<OrderbyType> less{};

  size_type lo{0};
  size_type hi{i + 1};
  size_type step{1};

  while (step <= i) {
    auto const probe = i - step;
    if (less(orderby_begin[probe], offset_value)) {
      lo = probe + 1;
      break;
    }

    hi = probe + 1;
    if (probe == 0) { break; }
    step = step > (i / 2) ? i + 1 : step * 2;
  }

  return 1 + cuda::std::distance(
               thrust::lower_bound(thrust::seq, orderby_begin + lo, orderby_begin + hi, offset_value, less),
               orderby_begin + i);
}

template <typename OrderbyType, typename DeltaType>
__device__ size_type preceding_start_hint_ascending_closed(
  size_type i,
  typename column_device_view::const_iterator<OrderbyType> orderby_begin,
  DeltaType const* __restrict__ row_delta)
{
  auto const [offset_value, _] =
    rolling::saturating<cuda::std::minus<>>{}(orderby_begin[i], *row_delta);
  rolling::less<OrderbyType> less{};

  if constexpr (cuda::std::is_same_v<OrderbyType, timestamp_ms> &&
                cuda::std::is_same_v<DeltaType, duration_ms>) {
    auto const delta_ms = row_delta->count();
    if (delta_ms >= 0) {
      auto const hint = static_cast<size_type>(
        cuda::std::min(static_cast<int64_t>(i), static_cast<int64_t>(delta_ms / 1000)));
      auto const candidate        = i - hint;
      auto constexpr linear_limit = size_type{8};

      if (less(orderby_begin[candidate], offset_value)) {
        size_type start{candidate + 1};
        size_type steps{0};
        while (start < i && less(orderby_begin[start], offset_value) && steps < linear_limit) {
          ++start;
          ++steps;
        }

        auto const lower = thrust::lower_bound(
          thrust::seq, orderby_begin + start, orderby_begin + i + 1, offset_value, less);
        return cuda::std::distance(orderby_begin, lower);
      }

      size_type start{candidate};
      size_type steps{0};
      while (start > 0 && !less(orderby_begin[start - 1], offset_value) && steps < linear_limit) {
        --start;
        ++steps;
      }
      if (start == 0 || less(orderby_begin[start - 1], offset_value)) { return start; }

      size_type lo{0};
      size_type hi{start + 1};
      size_type step{1};

      while (step <= start) {
        auto const probe = start - step;
        if (less(orderby_begin[probe], offset_value)) {
          lo = probe + 1;
          break;
        }

        hi = probe + 1;
        if (probe == 0) { break; }
        step = step > (start / 2) ? start + 1 : step * 2;
      }

      auto const lower =
        thrust::lower_bound(thrust::seq, orderby_begin + lo, orderby_begin + hi, offset_value, less);
      return cuda::std::distance(orderby_begin, lower);
    }
  }

  auto const preceding_distance =
    preceding_distance_exponential_ascending_closed(i, orderby_begin, row_delta);
  return i - preceding_distance + 1;
}

template <typename OrderbyType>
__device__ size_type following_zero_distance_ascending(
  size_type row,
  size_type num_rows,
  typename column_device_view::const_iterator<OrderbyType> orderby_begin)
{
  if (row + 1 >= num_rows || !(orderby_begin[row + 1] == orderby_begin[row])) {
    return size_type{0};
  }

  auto const upper =
    thrust::upper_bound(thrust::seq,
                        orderby_begin + row + 1,
                        orderby_begin + num_rows,
                        orderby_begin[row],
                        rolling::less<OrderbyType>{});
  return cuda::std::distance(orderby_begin + row + 1, upper);
}

template <typename InputType>
__device__ int64_t sum_input_range(InputType const* __restrict__ input,
                                   size_type first,
                                   size_type last)
{
  int64_t sum{0};
  for (auto row = first; row < last; ++row) {
    sum += static_cast<int64_t>(input[row]);
  }
  return sum;
}

template <typename OrderbyType, typename DeltaType, typename InputType, int block_size>
__launch_bounds__(block_size) CUDF_KERNEL
  void range_sum_row_deltas_asc_zero_all_valid(
    size_type num_rows,
    InputType const* __restrict__ input,
    typename column_device_view::const_iterator<OrderbyType> orderby_begin,
    DeltaType const* __restrict__ preceding_delta,
    int64_t* __restrict__ output_delta)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;

  while (i < num_rows) {
    auto const row       = static_cast<size_type>(i);
    auto const row_value = orderby_begin[row];

    if (row > 0 && orderby_begin[row - 1] == row_value) {
      output_delta[row] = int64_t{0};
    } else {
      auto const group_end =
        row + following_zero_distance_ascending(row, num_rows, orderby_begin) + 1;
      auto const start = preceding_start_hint_ascending_closed(row, orderby_begin, preceding_delta);
      auto const previous_start = [&]() {
        if (row == 0) { return size_type{0}; }

        auto const [previous_offset, _] =
          rolling::saturating<cuda::std::minus<>>{}(orderby_begin[row - 1], *preceding_delta);
        rolling::less<OrderbyType> less{};
        auto previous = start;
        while (previous > 0 && !less(orderby_begin[previous - 1], previous_offset)) {
          --previous;
        }
        return previous;
      }();

      output_delta[row] =
        sum_input_range(input, row, group_end) - sum_input_range(input, previous_start, start);
    }

    i += stride;
  }
}

template <typename OrderbyType, typename DeltaType, typename OutputType, int block_size>
__launch_bounds__(block_size) CUDF_KERNEL
  void range_sum_from_orderby_prefix_asc_zero_all_valid(
    size_type num_rows,
    OutputType const* __restrict__ prefix,
    typename column_device_view::const_iterator<OrderbyType> orderby_begin,
    DeltaType const* __restrict__ preceding_delta,
    mutable_column_device_view output)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;

  auto active_threads = __ballot_sync(0xffff'ffffu, i < num_rows);
  while (i < num_rows) {
    auto const row = static_cast<size_type>(i);
    auto const preceding_distance =
      preceding_distance_exponential_ascending_closed(row, orderby_begin, preceding_delta);
    auto const following_distance =
      following_zero_distance_ascending(row, num_rows, orderby_begin);
    auto const start = row - preceding_distance + 1;
    auto const end   = row + following_distance + 1;
    auto const prior = start > 0 ? prefix[start - 1] : OutputType{};
    output.element<OutputType>(row) = prefix[end - 1] - prior;

    if (0 == threadIdx.x % cudf::detail::warp_size) {
      output.set_mask_word(cudf::word_index(row), active_threads);
    }

    i += stride;
    active_threads = __ballot_sync(active_threads, i < num_rows);
  }
}

template <typename OrderbyType, typename DeltaType, typename OutputType, int block_size>
__launch_bounds__(block_size) CUDF_KERNEL void range_sum_from_orderby_prefix_exp_all_valid(
  size_type num_rows,
  OutputType const* __restrict__ prefix,
  typename column_device_view::const_iterator<OrderbyType> orderby_begin,
  DeltaType const* __restrict__ preceding_delta,
  DeltaType const* __restrict__ following_delta,
  order sort_order,
  bool following_is_zero,
  mutable_column_device_view output)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;
  auto const groups              = rolling::ungrouped{num_rows};
  auto const following =
    rolling::bounded_distance_functor<rolling::ungrouped, OrderbyType, DeltaType, bounded_closed>{
      groups, rolling::direction::FOLLOWING, sort_order, orderby_begin, following_delta};

  auto active_threads = __ballot_sync(0xffff'ffffu, i < num_rows);
  while (i < num_rows) {
    auto const row = static_cast<size_type>(i);
    auto const following_distance = [&]() {
      if constexpr (!cuda::std::is_floating_point_v<OrderbyType>) {
        if (following_is_zero &&
            (row + 1 >= num_rows || !(orderby_begin[row + 1] == orderby_begin[row]))) {
          return size_type{0};
        }
      }
      return following(row);
    }();
    auto const preceding_distance =
      preceding_distance_exponential<OrderbyType, DeltaType, bounded_closed>(
        row, orderby_begin, preceding_delta, sort_order);
    auto const start = row - preceding_distance + 1;
    auto const end   = row + following_distance + 1;
    auto const prior = start > 0 ? prefix[start - 1] : OutputType{};
    output.element<OutputType>(row) = prefix[end - 1] - prior;

    if (0 == threadIdx.x % cudf::detail::warp_size) {
      output.set_mask_word(cudf::word_index(row), active_threads);
    }

    i += stride;
    active_threads = __ballot_sync(active_threads, i < num_rows);
  }
}

struct range_sum_prefix_dispatcher {
  template <typename InputType>
  std::unique_ptr<column> operator()(column_view const& input,
                                     column_view const& preceding,
                                     column_view const& following,
                                     size_type min_periods,
                                     bool current_row_always_in_window,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr) const
  {
    if constexpr (!cudf::detail::is_valid_aggregation<InputType, aggregation::SUM>() ||
                  cuda::std::is_void_v<target_type_t<InputType, aggregation::SUM>> ||
                  !cudf::is_fixed_width<InputType>()) {
      return nullptr;
    } else {
      using ResultType       = target_type_t<InputType, aggregation::SUM>;
      using InputDeviceType  = device_storage_type_t<InputType>;
      using ResultDeviceType = device_storage_type_t<ResultType>;

      auto const result_type = cudf::is_fixed_point<InputType>()
                                 ? data_type{type_to_id<ResultType>(), input.type().scale()}
                                 : data_type{type_to_id<ResultType>()};

      auto prefix =
        make_fixed_width_column(result_type, input.size(), mask_state::UNALLOCATED, stream, mr);
      auto const output_is_always_valid = current_row_always_in_window && min_periods <= 1;
      auto output                       = make_fixed_width_column(
        result_type,
        input.size(),
        mask_state::UNINITIALIZED,
        stream,
        mr);

      auto d_input = column_device_view::create(input, stream);
      auto const input_begin =
        thrust::make_transform_iterator(d_input->begin<InputDeviceType>(),
                                        [] __device__(InputDeviceType value) -> ResultDeviceType {
                                          return static_cast<ResultDeviceType>(value);
                                        });

      thrust::inclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                             input_begin,
                             input_begin + input.size(),
                             prefix->mutable_view().begin<ResultDeviceType>());

      auto d_output = mutable_column_device_view::create(output->mutable_view(), stream);
      auto constexpr block_size = 256;
      auto const grid           = cudf::detail::grid_1d(input.size(), block_size);
      if (output_is_always_valid) {
        range_sum_from_prefix_all_valid<ResultDeviceType, block_size>
          <<<grid.num_blocks, block_size, 0, stream.value()>>>(
            input.size(),
            prefix->view().begin<ResultDeviceType>(),
            preceding.begin<size_type>(),
            following.begin<size_type>(),
            *d_output);
        CUDF_CHECK_CUDA(stream.value());
        output->set_null_count(0);
        return output;
      }

      auto d_valid_count =
        cudf::detail::device_scalar<size_type>{0, stream, cudf::get_current_device_resource_ref()};

      range_sum_from_prefix<ResultDeviceType, block_size>
        <<<grid.num_blocks, block_size, 0, stream.value()>>>(input.size(),
                                                             prefix->view().begin<ResultDeviceType>(),
                                                             preceding.begin<size_type>(),
                                                             following.begin<size_type>(),
                                                             *d_output,
                                                             min_periods,
                                                             d_valid_count.data());
      CUDF_CHECK_CUDA(stream.value());

      auto const valid_count = d_valid_count.value(stream);
      output->set_null_count(output->size() - valid_count);
      return output;
    }
  }
};

template <typename InputType>
struct direct_range_sum_orderby_dispatcher {
  template <typename OrderbyType>
  std::unique_ptr<column> operator()(column_view const& input,
                                     column_view const& orderby,
                                     order sort_order,
                                     range_window_bounds const& preceding,
                                     range_window_bounds const& following,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr) const
  {
    if constexpr (!(cudf::is_timestamp<OrderbyType>() || cudf::is_numeric_not_bool<OrderbyType>()) ||
                  !cudf::detail::is_valid_aggregation<InputType, aggregation::SUM>() ||
                  cuda::std::is_void_v<target_type_t<InputType, aggregation::SUM>> ||
                  !cudf::is_fixed_width<InputType>()) {
      return nullptr;
    } else {
      using ResultType        = target_type_t<InputType, aggregation::SUM>;
      using InputDeviceType   = device_storage_type_t<InputType>;
      using ResultDeviceType  = device_storage_type_t<ResultType>;
      using RangeType         = cudf::detail::range_type<OrderbyType>;
      using RangeScalarType   = cudf::scalar_type_t<RangeType>;
      using RangeDeviceType   = device_storage_type_t<RangeType>;

      if (preceding.range_scalar().type().id() != cudf::type_to_id<RangeType>() ||
          following.range_scalar().type().id() != cudf::type_to_id<RangeType>()) {
        return nullptr;
      }

      static_cast<void>(range_comparable_value<OrderbyType>(preceding, orderby.type(), stream));
      auto const following_value = range_comparable_value<OrderbyType>(following, orderby.type(), stream);
      auto const following_is_zero = following_value == range_rep_type<OrderbyType>{0};

      auto const result_type = cudf::is_fixed_point<InputType>()
                                 ? data_type{type_to_id<ResultType>(), input.type().scale()}
                                 : data_type{type_to_id<ResultType>()};

      if constexpr (cuda::std::is_same_v<InputDeviceType, int32_t> &&
                    cuda::std::is_same_v<ResultDeviceType, int64_t> &&
                    cuda::std::is_same_v<OrderbyType, timestamp_ms> &&
                    cuda::std::is_same_v<RangeDeviceType, duration_ms>) {
        if (sort_order == order::ASCENDING && following_is_zero) {
          auto output =
            make_fixed_width_column(result_type, input.size(), mask_state::UNALLOCATED, stream, mr);
          auto const output_data = output->mutable_view().data<ResultDeviceType>();
          auto d_orderby        = column_device_view::create(orderby, stream);
          auto const input_data = input.begin<InputDeviceType>();
          auto const orderby_begin = d_orderby->begin<OrderbyType>();
          auto const preceding_data =
            static_cast<RangeScalarType const&>(preceding.range_scalar()).data();
          auto const num_rows = input.size();
          auto const delta_begin = cudf::detail::make_counting_transform_iterator(
            size_type{0},
            cuda::proclaim_return_type<int64_t>(
              [input_data, orderby_begin, preceding_data, num_rows] __device__(size_type row) {
                auto const row_value = orderby_begin[row];
                if (row > 0 && orderby_begin[row - 1] == row_value) { return int64_t{0}; }

                auto const group_end =
                  row + following_zero_distance_ascending(row, num_rows, orderby_begin) + 1;
                auto const start =
                  preceding_start_hint_ascending_closed(row, orderby_begin, preceding_data);
                auto const previous_start = [&]() {
                  if (row == 0) { return size_type{0}; }

                  auto const [previous_offset, _] =
                    rolling::saturating<cuda::std::minus<>>{}(orderby_begin[row - 1],
                                                               *preceding_data);
                  rolling::less<OrderbyType> less{};
                  auto previous = start;
                  while (previous > 0 && !less(orderby_begin[previous - 1], previous_offset)) {
                    --previous;
                  }
                  return previous;
                }();

                return sum_input_range(input_data, row, group_end) -
                       sum_input_range(input_data, previous_start, start);
              }));

          thrust::inclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                                 delta_begin,
                                 delta_begin + input.size(),
                                 output_data);
          output->set_null_count(0);
          return output;
        }
      }

      auto prefix =
        make_fixed_width_column(result_type, input.size(), mask_state::UNALLOCATED, stream, mr);
      auto output =
        make_fixed_width_column(result_type, input.size(), mask_state::UNINITIALIZED, stream, mr);

      auto d_input = column_device_view::create(input, stream);
      auto const input_begin =
        thrust::make_transform_iterator(d_input->begin<InputDeviceType>(),
                                        [] __device__(InputDeviceType value) -> ResultDeviceType {
                                          return static_cast<ResultDeviceType>(value);
                                        });

      thrust::inclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                             input_begin,
                             input_begin + input.size(),
                             prefix->mutable_view().begin<ResultDeviceType>());

      auto d_orderby = column_device_view::create(orderby, stream);
      auto d_output  = mutable_column_device_view::create(output->mutable_view(), stream);
      auto constexpr block_size = 256;
      auto const grid           = cudf::detail::grid_1d(input.size(), block_size);
      if constexpr (!cuda::std::is_floating_point_v<OrderbyType>) {
        if (sort_order == order::ASCENDING && following_is_zero) {
          range_sum_from_orderby_prefix_asc_zero_all_valid<OrderbyType,
                                                           RangeDeviceType,
                                                           ResultDeviceType,
                                                           block_size>
            <<<grid.num_blocks, block_size, 0, stream.value()>>>(
              input.size(),
              prefix->view().begin<ResultDeviceType>(),
              d_orderby->begin<OrderbyType>(),
              static_cast<RangeScalarType const&>(preceding.range_scalar()).data(),
              *d_output);
        } else {
          range_sum_from_orderby_prefix_exp_all_valid<OrderbyType,
                                                      RangeDeviceType,
                                                      ResultDeviceType,
                                                      block_size>
            <<<grid.num_blocks, block_size, 0, stream.value()>>>(
              input.size(),
              prefix->view().begin<ResultDeviceType>(),
              d_orderby->begin<OrderbyType>(),
              static_cast<RangeScalarType const&>(preceding.range_scalar()).data(),
              static_cast<RangeScalarType const&>(following.range_scalar()).data(),
              sort_order,
              following_is_zero,
              *d_output);
        }
      } else {
        range_sum_from_orderby_prefix_exp_all_valid<OrderbyType, RangeDeviceType, ResultDeviceType, block_size>
          <<<grid.num_blocks, block_size, 0, stream.value()>>>(
            input.size(),
            prefix->view().begin<ResultDeviceType>(),
            d_orderby->begin<OrderbyType>(),
            static_cast<RangeScalarType const&>(preceding.range_scalar()).data(),
            static_cast<RangeScalarType const&>(following.range_scalar()).data(),
            sort_order,
            following_is_zero,
            *d_output);
      }
      CUDF_CHECK_CUDA(stream.value());

      output->set_null_count(0);
      return output;
    }
  }
};

struct direct_range_sum_input_dispatcher {
  template <typename InputType>
  std::unique_ptr<column> operator()(column_view const& input,
                                     column_view const& orderby,
                                     order sort_order,
                                     range_window_bounds const& preceding,
                                     range_window_bounds const& following,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr) const
  {
    return cudf::type_dispatcher(orderby.type(),
                                 direct_range_sum_orderby_dispatcher<InputType>{},
                                 input,
                                 orderby,
                                 sort_order,
                                 preceding,
                                 following,
                                 stream,
                                 mr);
  }
};

std::unique_ptr<column> try_range_sum_prefix_rolling(column_view const& input,
                                                     column_view const& preceding,
                                                     column_view const& following,
                                                     size_type min_periods,
                                                     bool current_row_always_in_window,
                                                     rolling_aggregation const& aggr,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr)
{
  if (aggr.kind != aggregation::SUM || input.has_nulls()) { return nullptr; }
  return cudf::type_dispatcher(input.type(),
                               range_sum_prefix_dispatcher{},
                               input,
                               preceding,
                               following,
                               min_periods,
                               current_row_always_in_window,
                               stream,
                               mr);
}

std::unique_ptr<column> try_direct_range_sum_prefix_rolling(table_view const& group_keys,
                                                            column_view const& orderby,
                                                            order sort_order,
                                                            column_view const& input,
                                                            range_window_bounds const& preceding,
                                                            range_window_bounds const& following,
                                                            size_type min_periods,
                                                            rolling_aggregation const& aggr,
                                                            rmm::cuda_stream_view stream,
                                                            rmm::device_async_resource_ref mr)
{
  if (group_keys.num_columns() != 0 || aggr.kind != aggregation::SUM || input.has_nulls() ||
      orderby.has_nulls() || min_periods > 1 || preceding.is_unbounded() ||
      following.is_unbounded() || preceding.is_current_row() || following.is_current_row()) {
    return nullptr;
  }

  return cudf::type_dispatcher(input.type(),
                               direct_range_sum_input_dispatcher{},
                               input,
                               orderby,
                               sort_order,
                               preceding,
                               following,
                               stream,
                               mr);
}

}  // namespace

std::unique_ptr<column> grouped_rolling_window(table_view const& group_keys,
                                               column_view const& input,
                                               column_view const& default_outputs,
                                               window_bounds preceding_window_bounds,
                                               window_bounds following_window_bounds,
                                               size_type min_periods,
                                               rolling_aggregation const& aggr,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();

  if (input.is_empty()) { return cudf::detail::empty_output_for_rolling_aggregation(input, aggr); }

  CUDF_EXPECTS((group_keys.num_columns() == 0 || group_keys.num_rows() == input.size()),
               "Size mismatch between group_keys and input vector.");

  CUDF_EXPECTS((min_periods >= 0), "min_periods must be non-negative");

  CUDF_EXPECTS((default_outputs.is_empty() || default_outputs.size() == input.size()),
               "Defaults column must be either empty or have as many rows as the input column.");

  // Detect and bypass fully UNBOUNDED windows.
  if (can_optimize_unbounded_window(preceding_window_bounds.is_unbounded(),
                                    following_window_bounds.is_unbounded(),
                                    min_periods,
                                    aggr)) {
    return optimized_unbounded_window(group_keys, input, aggr, stream, mr);
  }

  auto const preceding_window = preceding_window_bounds.value();
  auto const following_window = following_window_bounds.value();

  CUDF_EXPECTS(-(preceding_window - 1) <= following_window,
               "Preceding window bounds must precede the following window bounds.");

  if (group_keys.num_columns() == 0) {
    // No Groupby columns specified. Treat as one big group.
    return detail::rolling_window(
      input, default_outputs, preceding_window, following_window, min_periods, aggr, stream, mr);
  }

  using sort_groupby_helper = cudf::groupby::detail::sort::sort_groupby_helper;

  auto const use_prefix_sum =
    can_use_grouped_prefix_sum(input, default_outputs, preceding_window, following_window, aggr);
  if (use_prefix_sum && min_periods <= 1 && can_use_sorted_int32_group_offsets(group_keys)) {
    return grouped_prefix_sum_sorted_int32_all_valid_window(
      input, group_keys.column(0), preceding_window, stream, mr);
  }

  sort_groupby_helper helper{group_keys, cudf::null_policy::INCLUDE, cudf::sorted::YES, {}};
  auto const& group_offsets{helper.group_offsets(stream)};

  // `group_offsets` are interpreted in adjacent pairs, each pair representing the offsets
  // of the first, and one past the last elements in a group.
  //
  // If `group_offsets` is not empty, it must contain at least two offsets:
  //   a. 0, indicating the first element in `input`
  //   b. input.size(), indicating one past the last element in `input`.
  //
  // Thus, for an input of 1000 rows,
  //   0. [] indicates a single group, spanning the entire column.
  //   1  [10] is invalid.
  //   2. [0, 1000] indicates a single group, spanning the entire column (thus, equivalent to no
  //   groups.)
  //   3. [0, 500, 1000] indicates two equal-sized groups: [0,500), and [500,1000).

  if (use_prefix_sum && min_periods <= 1) {
    return grouped_prefix_sum_rolling_all_valid_window(
      input, preceding_window, group_offsets, stream, mr);
  }

  auto const& group_labels{helper.group_labels(stream)};

  if (aggr.kind == aggregation::CUDA || aggr.kind == aggregation::PTX) {
    cudf::detail::preceding_window_wrapper grouped_preceding_window{
      group_offsets.data(), group_labels.data(), preceding_window};

    cudf::detail::following_window_wrapper grouped_following_window{
      group_offsets.data(), group_labels.data(), following_window};

    return cudf::detail::rolling_window_udf(input,
                                            grouped_preceding_window,
                                            "cudf::detail::preceding_window_wrapper",
                                            grouped_following_window,
                                            "cudf::detail::following_window_wrapper",
                                            min_periods,
                                            aggr,
                                            stream,
                                            mr);
  } else {
    if (use_prefix_sum) {
      return grouped_prefix_sum_rolling_window(
        input, preceding_window, min_periods, group_offsets, group_labels, stream, mr);
    }

    namespace utils = cudf::detail::rolling;
    auto groups     = utils::grouped{group_labels.data(), group_offsets.data()};
    auto preceding =
      utils::make_clamped_window_iterator<utils::direction::PRECEDING>(preceding_window, groups);
    auto following =
      utils::make_clamped_window_iterator<utils::direction::FOLLOWING>(following_window, groups);
    return cudf::detail::rolling_window(
      input, default_outputs, preceding, following, min_periods, aggr, stream, mr);
  }
}

}  // namespace detail

std::unique_ptr<column> grouped_rolling_window(table_view const& group_keys,
                                               column_view const& input,
                                               column_view const& default_outputs,
                                               window_bounds preceding_window_bounds,
                                               window_bounds following_window_bounds,
                                               size_type min_periods,
                                               rolling_aggregation const& aggr,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  return detail::grouped_rolling_window(group_keys,
                                        input,
                                        default_outputs,
                                        preceding_window_bounds,
                                        following_window_bounds,
                                        min_periods,
                                        aggr,
                                        stream,
                                        mr);
}

std::unique_ptr<column> grouped_rolling_window(table_view const& group_keys,
                                               column_view const& input,
                                               size_type preceding_window,
                                               size_type following_window,
                                               size_type min_periods,
                                               rolling_aggregation const& aggr,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  return grouped_rolling_window(group_keys,
                                input,
                                window_bounds::get(preceding_window),
                                window_bounds::get(following_window),
                                min_periods,
                                aggr,
                                stream,
                                mr);
}

std::unique_ptr<column> grouped_rolling_window(table_view const& group_keys,
                                               column_view const& input,
                                               window_bounds preceding_window,
                                               window_bounds following_window,
                                               size_type min_periods,
                                               rolling_aggregation const& aggr,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  return detail::grouped_rolling_window(group_keys,
                                        input,
                                        empty_like(input)->view(),
                                        preceding_window,
                                        following_window,
                                        min_periods,
                                        aggr,
                                        stream,
                                        mr);
}

std::unique_ptr<column> grouped_rolling_window(table_view const& group_keys,
                                               column_view const& input,
                                               column_view const& default_outputs,
                                               size_type preceding_window,
                                               size_type following_window,
                                               size_type min_periods,
                                               rolling_aggregation const& aggr,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  return detail::grouped_rolling_window(group_keys,
                                        input,
                                        default_outputs,
                                        window_bounds::get(preceding_window),
                                        window_bounds::get(following_window),
                                        min_periods,
                                        aggr,
                                        stream,
                                        mr);
}

namespace detail {

std::unique_ptr<table> grouped_range_rolling_window(table_view const& group_keys,
                                                    column_view const& orderby,
                                                    order order,
                                                    null_order null_order,
                                                    range_window_type preceding,
                                                    range_window_type following,
                                                    host_span<rolling_request const> requests,
                                                    rmm::cuda_stream_view stream,
                                                    rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<column>> results;
  results.reserve(requests.size());
  // Can we avoid making the window bounds?
  if (std::all_of(requests.begin(), requests.end(), [](rolling_request const& req) {
        return req.values.is_empty();
      })) {
    std::transform(requests.begin(),
                   requests.end(),
                   std::back_inserter(results),
                   [](rolling_request const& req) {
                     return cudf::detail::empty_output_for_rolling_aggregation(req.values,
                                                                               *req.aggregation);
                   });
    return std::make_unique<table>(std::move(results));
  }
  CUDF_EXPECTS(std::all_of(requests.begin(),
                           requests.end(),
                           [&orderby](rolling_request const& req) {
                             return req.values.size() == orderby.size();
                           }),
               "Size mismatch between request columns and orderby column.");

  // Can we do an optimized fully unbounded aggregation in all cases?
  if (std::all_of(requests.begin(), requests.end(), [&](rolling_request const& req) {
        return can_optimize_unbounded_window(std::holds_alternative<unbounded>(preceding),
                                             std::holds_alternative<unbounded>(following),
                                             req.min_periods,
                                             *req.aggregation);
      })) {
    std::transform(requests.begin(),
                   requests.end(),
                   std::back_inserter(results),
                   [&](rolling_request const& req) {
                     return optimized_unbounded_window(
                       group_keys, req.values, *req.aggregation, stream, mr);
                   });
    return std::make_unique<table>(std::move(results));
  }
  // OK, need to do the more complicated thing
  auto [preceding_column, following_column] =
    make_range_windows(group_keys,
                       orderby,
                       order,
                       null_order,
                       preceding,
                       following,
                       stream,
                       cudf::get_current_device_resource_ref());
  auto const& preceding_view = preceding_column->view();
  auto const& following_view = following_column->view();
  auto const current_row_always_in_window = !std::holds_alternative<bounded_open>(preceding);
  std::transform(
    requests.begin(), requests.end(), std::back_inserter(results), [&](rolling_request const& req) {
      if (can_optimize_unbounded_window(std::holds_alternative<unbounded>(preceding),
                                        std::holds_alternative<unbounded>(following),
                                        req.min_periods,
                                        *req.aggregation)) {
        return optimized_unbounded_window(group_keys, req.values, *req.aggregation, stream, mr);
      } else if (auto result = try_range_sum_prefix_rolling(req.values,
                                                            preceding_view,
                                                            following_view,
                                                            req.min_periods,
                                                            current_row_always_in_window,
                                                            *req.aggregation,
                                                            stream,
                                                            mr)) {
        return result;
      } else {
        return detail::rolling_window(req.values,
                                      preceding_view,
                                      following_view,
                                      req.min_periods,
                                      *req.aggregation,
                                      stream,
                                      mr);
      }
    });
  return std::make_unique<table>(std::move(results));
}

[[nodiscard]] static null_order deduce_null_order(
  column_view const& orderby,
  order order,
  rmm::device_uvector<size_type> const& offsets,
  rmm::device_uvector<size_type> const& per_group_nulls,
  rmm::cuda_stream_view stream)
{
  auto d_orderby = column_device_view::create(orderby, stream);
  if (order == order::ASCENDING) {
    // Sort order is ASCENDING
    // null_order was either BEFORE or AFTER
    // If at least one group has a null at the beginning and that
    // group has more entries than the null count of the group, must
    // be nulls at starts of groups (BEFORE),otherwise must be nulls at end (AFTER)
    auto it = cudf::detail::make_counting_transform_iterator(
      size_type{0},
      cuda::proclaim_return_type<bool>(
        [d_orderby       = *d_orderby,
         d_offsets       = offsets.data(),
         nulls_per_group = per_group_nulls.data()] __device__(size_type i) -> bool {
          return nulls_per_group[i] < (d_offsets[i + 1] - d_offsets[i]) &&
                 d_orderby.is_null_nocheck(d_offsets[i]);
        }));
    auto is_before =
      thrust::reduce(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     it,
                     it + offsets.size() - 1,
                     false,
                     cuda::std::logical_or<>{});
    return is_before ? null_order::BEFORE : null_order::AFTER;
  } else {
    // Sort order is DESCENDING
    // null_order was either BEFORE or AFTER
    // If at least one group has a null at the end and that group has
    // more entries than the null count of the group must be nulls at ends of groups (BEFORE).
    // Otherwise must be nulls at start (AFTER)
    auto it = cudf::detail::make_counting_transform_iterator(
      size_type{0},
      cuda::proclaim_return_type<bool>(
        [d_orderby       = *d_orderby,
         d_offsets       = offsets.data(),
         nulls_per_group = per_group_nulls.data()] __device__(size_type i) -> bool {
          return nulls_per_group[i] < (d_offsets[i + 1] - d_offsets[i]) &&
                 d_orderby.is_null_nocheck(d_offsets[i + 1] - 1);
        }));
    auto is_before =
      thrust::reduce(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     it,
                     it + offsets.size() - 1,
                     false,
                     cuda::std::logical_or<>{});
    return is_before ? null_order::BEFORE : null_order::AFTER;
  }
}

/**
 * @copydoc  std::unique_ptr<column> grouped_range_rolling_window(
 *               table_view const& group_keys,
 *               column_view const& orderby_column,
 *               cudf::order const& order,
 *               column_view const& input,
 *               range_window_bounds const& preceding,
 *               range_window_bounds const& following,
 *               size_type min_periods,
 *               rolling_aggregation const& aggr,
 *               rmm::device_async_resource_ref mr );
 *
 * @param stream CUDA stream used for device memory operations and kernel launches.
 */
std::unique_ptr<column> grouped_range_rolling_window(table_view const& group_keys,
                                                     column_view const& order_by_column,
                                                     cudf::order const& order,
                                                     column_view const& input,
                                                     range_window_bounds const& preceding,
                                                     range_window_bounds const& following,
                                                     size_type min_periods,
                                                     rolling_aggregation const& aggr,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();

  if (input.is_empty()) { return cudf::detail::empty_output_for_rolling_aggregation(input, aggr); }

  CUDF_EXPECTS((group_keys.num_columns() == 0 || group_keys.num_rows() == input.size()),
               "Size mismatch between group_keys and input vector.");

  CUDF_EXPECTS((min_periods > 0), "min_periods must be positive");

  // Detect and bypass fully UNBOUNDED windows.
  if (can_optimize_unbounded_window(
        preceding.is_unbounded(), following.is_unbounded(), min_periods, aggr)) {
    return optimized_unbounded_window(group_keys, input, aggr, stream, mr);
  }

  if (auto result = try_direct_range_sum_prefix_rolling(group_keys,
                                                        order_by_column,
                                                        order,
                                                        input,
                                                        preceding,
                                                        following,
                                                        min_periods,
                                                        aggr,
                                                        stream,
                                                        mr)) {
    return result;
  }

  auto get_window_type = [](range_window_bounds const& bound) -> range_window_type {
    if (bound.is_unbounded()) {
      return unbounded{};
    } else if (bound.is_current_row()) {
      return current_row{};
    } else {
      return bounded_closed{bound.range_scalar()};
    }
  };
  auto [preceding_column, following_column] = [&]() {
    if (group_keys.num_columns() > 0 && order_by_column.has_nulls()) {
      using sort_helper = cudf::groupby::detail::sort::sort_groupby_helper;
      sort_helper helper{group_keys, null_policy::INCLUDE, sorted::YES, {}};
      auto const& labels   = helper.group_labels(stream);
      auto const& offsets  = helper.group_offsets(stream);
      auto per_group_nulls = order_by_column.has_nulls()
                               ? detail::nulls_per_group(order_by_column, offsets, stream)
                               : rmm::device_uvector<size_type>{0, stream};
      detail::rolling::preprocessed_group_info grouping{labels, offsets, per_group_nulls};
      auto null_order = deduce_null_order(order_by_column, order, offsets, per_group_nulls, stream);
      // Don't use make_range_windows since that reconstructs the grouping info.
      // This is polyfill code anyway, so can be removed after this public API is deprecated and
      // removed.
      return std::pair{
        detail::make_range_window(order_by_column,
                                  grouping,
                                  rolling::direction::PRECEDING,
                                  order,
                                  null_order,
                                  get_window_type(preceding),
                                  stream,
                                  cudf::get_current_device_resource_ref()),
        detail::make_range_window(order_by_column,
                                  grouping,
                                  rolling::direction::FOLLOWING,
                                  order,

                                  null_order,
                                  get_window_type(following),
                                  stream,
                                  cudf::get_current_device_resource_ref()),
      };
    } else {
      auto null_order =
        order_by_column.has_nulls()
          ? (((order == order::ASCENDING && order_by_column.null_count(0, 1, stream) == 1) ||
              (order == order::DESCENDING &&
               order_by_column.null_count(
                 order_by_column.size() - 1, order_by_column.size(), stream) == 1))
               ? null_order::BEFORE
               : null_order::AFTER)
          : null_order::BEFORE;
      return make_range_windows(group_keys,
                                order_by_column,
                                order,
                                null_order,
                                get_window_type(preceding),
                                get_window_type(following),
                                stream,
                                cudf::get_current_device_resource_ref());
    }
  }();

  if (auto result = try_range_sum_prefix_rolling(input,
                                                 preceding_column->view(),
                                                 following_column->view(),
                                                 min_periods,
                                                 true,
                                                 aggr,
                                                 stream,
                                                 mr)) {
    return result;
  }

  return detail::rolling_window(
    input, preceding_column->view(), following_column->view(), min_periods, aggr, stream, mr);
}

}  // namespace detail

/**
 * @copydoc grouped_range_rolling_window(
 *               table_view const& group_keys,
 *               column_view const& orderby_column,
 *               cudf::order const& order,
 *               column_view const& input,
 *               range_window_bounds const& preceding,
 *               range_window_bounds const& following,
 *               size_type min_periods,
 *               rolling_aggregation const& aggr,
 *               rmm::device_async_resource_ref mr );
 */
std::unique_ptr<column> grouped_range_rolling_window(table_view const& group_keys,
                                                     column_view const& timestamp_column,
                                                     cudf::order const& timestamp_order,
                                                     column_view const& input,
                                                     range_window_bounds const& preceding,
                                                     range_window_bounds const& following,
                                                     size_type min_periods,
                                                     rolling_aggregation const& aggr,
                                                     rmm::cuda_stream_view stream,
                                                     rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();
  return detail::grouped_range_rolling_window(group_keys,
                                              timestamp_column,
                                              timestamp_order,
                                              input,
                                              preceding,
                                              following,
                                              min_periods,
                                              aggr,
                                              stream,
                                              mr);
}

std::unique_ptr<table> grouped_range_rolling_window(table_view const& group_keys,
                                                    column_view const& orderby,
                                                    order order,
                                                    null_order null_order,
                                                    range_window_type preceding,
                                                    range_window_type following,
                                                    host_span<rolling_request const> requests,
                                                    rmm::cuda_stream_view stream,
                                                    rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(std::all_of(requests.begin(),
                           requests.end(),
                           [](rolling_request const& req) { return req.min_periods > 0; }),
               "All min_periods must be positive");
  return detail::grouped_range_rolling_window(
    group_keys, orderby, order, null_order, preceding, following, requests, stream, mr);
}

}  // namespace cudf

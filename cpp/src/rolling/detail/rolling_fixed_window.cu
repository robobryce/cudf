/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rolling.cuh"
#include "rolling_udf.cuh"
#include "rolling_utils.cuh"

#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_load.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cuda/std/algorithm>
#include <cuda/std/functional>
#include <thrust/scan.h>

#include <type_traits>

namespace cudf::detail {
namespace {

template <typename OutputType, int block_size>
CUDF_KERNEL void fixed_sum_difference_kernel(OutputType const* __restrict__ prefix,
                                             OutputType* __restrict__ output,
                                             size_type num_rows,
                                             size_type preceding_window,
                                             size_type following_window)
{
  thread_index_type i            = blockIdx.x * block_size + threadIdx.x;
  thread_index_type const stride = block_size * gridDim.x;
  auto const n                   = static_cast<int64_t>(num_rows);

  while (i < num_rows) {
    auto const row = static_cast<int64_t>(i);
    auto const start =
      static_cast<size_type>(cuda::std::max(int64_t{0},
                                            row - static_cast<int64_t>(preceding_window) +
                                              int64_t{1}));
    auto const end =
      static_cast<size_type>(cuda::std::min(n,
                                            row + static_cast<int64_t>(following_window) +
                                              int64_t{1}));

    auto window_sum = prefix[end - 1];
    if (start > 0) { window_sum -= prefix[start - 1]; }
    output[i] = window_sum;

    i += stride;
  }
}

template <typename InputType, typename OutputType, int block_size, int items_per_thread>
CUDF_KERNEL void fixed_trailing_sum_tiled_scan_kernel(InputType const* __restrict__ input,
                                                      OutputType* __restrict__ output,
                                                      size_type num_rows,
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

  auto constexpr tile_size = block_size * items_per_thread;
  auto const tile_start    = static_cast<size_type>(blockIdx.x) * tile_size;
  if (tile_start >= num_rows) { return; }

  auto const valid_items =
    static_cast<int>(cuda::std::min(static_cast<size_type>(tile_size), num_rows - tile_start));

  auto const carry_begin =
    tile_start > preceding_window ? tile_start - preceding_window : size_type{0};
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

  if (tile_start >= preceding_window) {
    BlockLoad(temp_storage.load)
      .Load(input + tile_start - preceding_window, drop_items, valid_items, InputType{0});
    __syncthreads();
  } else if (tile_start + valid_items <= preceding_window) {
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
      drop_items[item] = InputType{0};
    }
  } else {
#pragma unroll
    for (int item = 0; item < items_per_thread; ++item) {
      auto const row =
        tile_start + static_cast<size_type>(threadIdx.x * items_per_thread + item);
      drop_items[item] =
        row < num_rows && row >= preceding_window ? input[row - preceding_window] : InputType{0};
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

template <typename InputType>
std::unique_ptr<column> fixed_trailing_sum_scan_window(column_view const& input,
                                                       size_type preceding_window,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  using InputStorage = device_storage_type_t<InputType>;
  using OutputType   = device_storage_type_t<target_type_t<InputType, aggregation::SUM>>;

  auto output =
    make_fixed_width_column(data_type{type_to_id<target_type_t<InputType, aggregation::SUM>>()},
                            input.size(),
                            mask_state::UNINITIALIZED,
                            stream,
                            mr);

  auto constexpr block_size       = 256;
  auto constexpr items_per_thread = 16;
  auto constexpr tile_size        = block_size * items_per_thread;
  if (preceding_window >= 1024 && input.size() >= tile_size * 4) {
    auto const grid =
      cudf::detail::grid_1d(input.size(), static_cast<size_type>(tile_size));
    fixed_trailing_sum_tiled_scan_kernel<InputStorage, OutputType, block_size, items_per_thread>
      <<<grid.num_blocks, block_size, 0, stream.value()>>>(
        input.begin<InputStorage>(),
        output->mutable_view().begin<OutputType>(),
        input.size(),
        preceding_window);
    CUDF_CHECK_CUDA(stream.value());
    return output;
  }

  auto input_begin = input.begin<InputStorage>();
  auto delta_begin = cudf::detail::make_counting_transform_iterator(
    size_type{0}, [input_begin, preceding_window] __device__(size_type i) -> OutputType {
      auto const addend = static_cast<OutputType>(input_begin[i]);
      auto const drop =
        i >= preceding_window ? static_cast<OutputType>(input_begin[i - preceding_window])
                              : OutputType{0};
      return addend - drop;
    });

  thrust::inclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         delta_begin,
                         delta_begin + input.size(),
                         output->mutable_view().begin<OutputType>(),
                         cuda::std::plus<OutputType>{});

  return output;
}

template <typename InputType>
std::unique_ptr<column> fixed_sum_prefix_window(column_view const& input,
                                                size_type preceding_window,
                                                size_type following_window,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  using InputStorage = device_storage_type_t<InputType>;
  using OutputType   = device_storage_type_t<target_type_t<InputType, aggregation::SUM>>;

  if (following_window == 0) {
    return fixed_trailing_sum_scan_window<InputType>(input, preceding_window, stream, mr);
  }

  auto prefix      = rmm::device_uvector<OutputType>(input.size(), stream);
  auto input_begin = input.begin<InputStorage>();
  auto value_begin = cudf::detail::make_counting_transform_iterator(
    size_type{0}, [input_begin] __device__(size_type i) -> OutputType {
      return static_cast<OutputType>(input_begin[i]);
    });

  thrust::inclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         value_begin,
                         value_begin + input.size(),
                         prefix.begin(),
                         cuda::std::plus<OutputType>{});

  auto output =
    make_fixed_width_column(data_type{type_to_id<target_type_t<InputType, aggregation::SUM>>()},
                            input.size(),
                            mask_state::UNINITIALIZED,
                            stream,
                            mr);

  auto constexpr block_size = 256;
  auto const grid           = cudf::detail::grid_1d(input.size(), block_size);
  fixed_sum_difference_kernel<OutputType, block_size>
    <<<grid.num_blocks, block_size, 0, stream.value()>>>(prefix.data(),
                                                         output->mutable_view().begin<OutputType>(),
                                                         input.size(),
                                                         preceding_window,
                                                         following_window);

  CUDF_CHECK_CUDA(stream.value());
  return output;
}

struct fixed_sum_prefix_dispatcher {
  template <typename InputType>
  std::unique_ptr<column> operator()(column_view const& input,
                                     size_type preceding_window,
                                     size_type following_window,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr) const
    requires(std::is_integral_v<InputType> && sizeof(InputType) < sizeof(int64_t))
  {
    return fixed_sum_prefix_window<InputType>(input, preceding_window, following_window, stream, mr);
  }

  template <typename InputType>
  std::unique_ptr<column> operator()(column_view const&,
                                     size_type,
                                     size_type,
                                     rmm::cuda_stream_view,
                                     rmm::device_async_resource_ref) const
    requires(!(std::is_integral_v<InputType> && sizeof(InputType) < sizeof(int64_t)))
  {
    return nullptr;
  }
};

}  // namespace

// Applies a fixed-size rolling window function to the values in a column.
std::unique_ptr<column> rolling_window(column_view const& input,
                                       column_view const& default_outputs,
                                       size_type preceding_window,
                                       size_type following_window,
                                       size_type min_periods,
                                       rolling_aggregation const& agg,
                                       rmm::cuda_stream_view stream,
                                       rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();

  if (input.is_empty()) { return cudf::detail::empty_output_for_rolling_aggregation(input, agg); }

  CUDF_EXPECTS((min_periods >= 0), "min_periods must be non-negative");

  CUDF_EXPECTS((default_outputs.is_empty() || default_outputs.size() == input.size()),
               "Defaults column must be either empty or have as many rows as the input column.");

  CUDF_EXPECTS(-(preceding_window - 1) <= following_window,
               "Preceding window bounds must precede the following window bounds.");

  if (agg.kind == aggregation::CUDA || agg.kind == aggregation::PTX) {
    // TODO: In future, might need to clamp preceding/following to column boundaries.
    return cudf::detail::rolling_window_udf(input,
                                            preceding_window,
                                            "cudf::size_type",
                                            following_window,
                                            "cudf::size_type",
                                            min_periods,
                                            agg,
                                            stream,
                                            mr);
  } else {
    if (agg.kind == aggregation::SUM && default_outputs.is_empty() && !input.has_nulls() &&
        min_periods == 1 && preceding_window > 0 && following_window >= 0) {
      auto prefix_result = cudf::type_dispatcher(input.type(),
                                                 fixed_sum_prefix_dispatcher{},
                                                 input,
                                                 preceding_window,
                                                 following_window,
                                                 stream,
                                                 mr);
      if (prefix_result) { return prefix_result; }
    }

    namespace utils = cudf::detail::rolling;
    auto groups     = utils::ungrouped{input.size()};
    auto preceding =
      utils::make_clamped_window_iterator<utils::direction::PRECEDING>(preceding_window, groups);
    auto following =
      utils::make_clamped_window_iterator<utils::direction::FOLLOWING>(following_window, groups);
    return cudf::detail::rolling_window(
      input, default_outputs, preceding, following, min_periods, agg, stream, mr);
  }
}
}  // namespace cudf::detail

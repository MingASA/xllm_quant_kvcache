/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/platform/cuda/host_kv_transfer.h"

#include <cuda_runtime_api.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace xllm::cuda {
namespace {

#if CUDART_VERSION >= 12080
// Bound descriptor scratch independently of prefix length. The Host KV layout
// guarantees that each mapping writes a distinct block in this batch.
constexpr size_t kBatchSize = 256;

cudaError_t copy_batch(const torch::Tensor* sources,
                       const torch::Tensor* destinations,
                       size_t count,
                       cudaStream_t stream) {
  std::array<void*, kBatchSize> src;
  std::array<void*, kBatchSize> dst;
  std::array<size_t, kBatchSize> bytes;
  for (size_t index = 0; index < count; ++index) {
    src[index] = sources[index].data_ptr();
    dst[index] = destinations[index].data_ptr();
    bytes[index] = sources[index].nbytes();
  }
  cudaMemcpyAttributes attributes{};
  // D2H must observe the compute-stream dependency on the copy stream.
  attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t first = 0;
#if CUDART_VERSION < 13000
  size_t failure_index = 0;
#endif
  return cudaMemcpyBatchAsync(dst.data(),
                              src.data(),
                              bytes.data(),
                              count,
                              &attributes,
                              &first,
                              /*numAttrs=*/1,
#if CUDART_VERSION < 13000
                              &failure_index,
#endif
                              stream);
}
#endif

}  // namespace

void CUDABatchMemcpy::init(int32_t device_id) {
  CHECK_GE(device_id, 0);
  CHECK(device_id_ < 0 || device_id_ == device_id);
  device_id_ = device_id;
#if CUDART_VERSION >= 12080
  int driver_version = 0;
  CHECK_EQ(cudaDriverGetVersion(&driver_version), cudaSuccess);
  use_batch_copy_ = driver_version >= 12080;
#endif
}

bool CUDABatchMemcpy::submit_h2d(const std::vector<torch::Tensor>& sources,
                                 const std::vector<torch::Tensor>& destinations,
                                 Stream* stream) {
  return submit(sources, destinations, stream, cudaMemcpyHostToDevice);
}

bool CUDABatchMemcpy::copy_d2h(const std::vector<torch::Tensor>& sources,
                               const std::vector<torch::Tensor>& destinations,
                               Stream* stream) {
  if (!submit(sources, destinations, stream, cudaMemcpyDeviceToHost)) {
    return false;
  }
  // HostKVConnector publishes pages as soon as this call completes.
  return stream->synchronize() == 0;
}

bool CUDABatchMemcpy::submit(const std::vector<torch::Tensor>& sources,
                             const std::vector<torch::Tensor>& destinations,
                             Stream* stream,
                             cudaMemcpyKind kind) const {
  if (stream == nullptr || device_id_ < 0 ||
      stream->get_stream()->device_index() != device_id_ ||
      sources.size() != destinations.size()) {
    LOG(ERROR) << "Invalid CUDA Host KV copy stream or tensor count.";
    return false;
  }
  const bool load = kind == cudaMemcpyHostToDevice;
  for (size_t i = 0; i < sources.size(); ++i) {
    const torch::Tensor& host = load ? sources[i] : destinations[i];
    const torch::Tensor& device = load ? destinations[i] : sources[i];
    if (!host.defined() || !device.defined() || !host.is_cpu() ||
        !device.is_cuda() || device.get_device() != device_id_ ||
        !host.is_contiguous() || !device.is_contiguous() ||
        host.nbytes() != device.nbytes()) {
      LOG(ERROR) << "Invalid CUDA Host KV copy at index " << i;
      return false;
    }
  }

  const auto guard = stream->set_stream_guard();
  cudaStream_t queue = stream->get_stream()->stream();
  for (size_t offset = 0; offset < sources.size();) {
    size_t count = 1;
    cudaError_t status;
#if CUDART_VERSION >= 12080
    if (use_batch_copy_ && queue != nullptr && sources.size() - offset > 1) {
      count = std::min(kBatchSize, sources.size() - offset);
      status = copy_batch(
          sources.data() + offset, destinations.data() + offset, count, queue);
    } else
#endif
    {
      status = cudaMemcpyAsync(destinations[offset].data_ptr(),
                               sources[offset].data_ptr(),
                               sources[offset].nbytes(),
                               kind,
                               queue);
    }
    if (status != cudaSuccess) {
      CHECK_EQ(cudaStreamSynchronize(queue), cudaSuccess)
          << "Failed to drain CUDA Host KV copies.";
      LOG(ERROR) << "CUDA Host KV submission failed at offset " << offset
                 << ": " << cudaGetErrorString(status);
      return false;
    }
    offset += count;
  }
  return true;
}

CUDALayerSynchronizer::CUDALayerSynchronizer(int64_t num_layers) {
  CHECK_GT(num_layers, 0);
  CHECK_LE(num_layers, std::numeric_limits<uint32_t>::max());
  events_.resize(static_cast<size_t>(num_layers));
}

uint32_t CUDALayerSynchronizer::size() const {
  return static_cast<uint32_t>(events_.size());
}

bool CUDALayerSynchronizer::record_stream(int64_t layer_index, Stream* stream) {
  if (stream == nullptr || layer_index < 0 || layer_index >= size()) {
    return false;
  }
  auto event = stream->record_event();
  if (!event) {
    return false;
  }
  {
    std::lock_guard lock(mutex_);
    if (aborted_ || events_[layer_index]) {
      return false;
    }
    events_[layer_index] = std::move(event);
  }
  ready_.notify_all();
  return true;
}

StreamEventPtr CUDALayerSynchronizer::wait_for_record(int64_t layer_index) {
  if (layer_index < 0 || layer_index >= size()) {
    return nullptr;
  }
  // Waiting on an unrecorded CUDA event would succeed immediately. Publish
  // only after recording, to both the consumer and the block-release thread.
  std::unique_lock lock(mutex_);
  ready_.wait(lock, [&] { return aborted_ || events_[layer_index]; });
  return aborted_ ? nullptr : events_[layer_index];
}

bool CUDALayerSynchronizer::synchronize_layer(int64_t layer_index) {
  const auto event = wait_for_record(layer_index);
  return event && event->synchronize();
}

bool CUDALayerSynchronizer::wait_layer_on_current_stream(int64_t layer_index) {
  const auto event = wait_for_record(layer_index);
  if (!event) {
    return false;
  }
  const Stream consumer(
      c10::cuda::getCurrentCUDAStream(event->c10_event().device_index()));
  return consumer.wait_event(event);
}

void CUDALayerSynchronizer::abort() {
  {
    std::lock_guard lock(mutex_);
    aborted_ = true;
  }
  ready_.notify_all();
}

}  // namespace xllm::cuda

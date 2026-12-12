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

#pragma once

#include <cuda_runtime_api.h>

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

#include "core/platform/batch_memcpy.h"
#include "core/platform/layer_synchronizer.h"

namespace xllm::cuda {

class CUDABatchMemcpy final : public BatchMemcpy {
 public:
  void init(int32_t device_id) override;
  bool submit_h2d(const std::vector<torch::Tensor>& sources,
                  const std::vector<torch::Tensor>& destinations,
                  Stream* stream) override;
  bool copy_d2h(const std::vector<torch::Tensor>& sources,
                const std::vector<torch::Tensor>& destinations,
                Stream* stream) override;

 private:
  bool submit(const std::vector<torch::Tensor>& sources,
              const std::vector<torch::Tensor>& destinations,
              Stream* stream,
              cudaMemcpyKind kind) const;

  int32_t device_id_ = -1;
  bool use_batch_copy_ = false;
};

class CUDALayerSynchronizer final : public LayerSynchronizer {
 public:
  explicit CUDALayerSynchronizer(int64_t num_layers);

  bool synchronize_layer(int64_t layer_index) override;
  bool wait_layer_on_current_stream(int64_t layer_index) override;
  bool record_stream(int64_t layer_index, Stream* stream) override;
  void abort() override;
  uint32_t size() const override;

 private:
  StreamEventPtr wait_for_record(int64_t layer_index);

  std::vector<StreamEventPtr> events_;
  std::mutex mutex_;
  std::condition_variable ready_;
  bool aborted_ = false;
};

}  // namespace xllm::cuda

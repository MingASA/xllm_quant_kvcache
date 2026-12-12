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

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <future>
#include <vector>

#include "core/platform/cuda/host_kv_transfer.h"

namespace xllm {
namespace {

TEST(CUDAHostKVTransferTest, RestoresFP8BitsAcrossBatchesOnAConsumerStream) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    GTEST_SKIP() << "CUDA device required for Host KV copies.";
  }
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  Stream copy;
  Stream consumer;
  cuda::CUDABatchMemcpy transfer;
  transfer.init(/*device_id=*/0);
  // Span more than one submission and include every E4M3 byte pattern.
  constexpr int64_t kPages = 513;
  constexpr int64_t kBytes = 16 * 2 * 128;
  const auto expected = torch::arange(kPages * kBytes, torch::kInt64)
                            .to(torch::kUInt8)
                            .view({kPages, kBytes});
  auto host = torch::empty({kPages, kBytes},
                           torch::dtype(torch::kFloat8_e4m3fn)
                               .device(torch::kCPU)
                               .pinned_memory(true));
  auto device = expected.to(torch::kCUDA).view(torch::kFloat8_e4m3fn);
  auto host_pages = host.unbind(/*dim=*/0);
  auto device_pages = device.unbind(/*dim=*/0);
  copy.wait_stream(Stream(c10::cuda::getCurrentCUDAStream()));
  ASSERT_TRUE(transfer.copy_d2h(device_pages, host_pages, &copy));
  EXPECT_TRUE(torch::equal(host.view(torch::kUInt8), expected));

  auto ready = create_layer_synchronizer(/*num_layers=*/1);
  ASSERT_NE(ready, nullptr);
  {
    const auto guard = copy.set_stream_guard();
    device.view(torch::kUInt8).zero_();
    ASSERT_TRUE(transfer.submit_h2d(host_pages, device_pages, &copy));
    ASSERT_TRUE(ready->record_stream(/*layer_index=*/0, &copy));
  }
  {
    const auto guard = consumer.set_stream_guard();
    ASSERT_TRUE(ready->wait_all_on_current_stream());
    EXPECT_TRUE(torch::equal(device.view(torch::kUInt8).cpu(), expected));
  }
  ASSERT_TRUE(ready->synchronize_all());
}

TEST(CUDAHostKVTransferTest, AbortReleasesConsumerAndCompletionWaiters) {
  auto ready = create_layer_synchronizer(/*num_layers=*/2);
  ASSERT_NE(ready, nullptr);
  auto consumer = std::async(std::launch::async, [&] {
    return ready->wait_layer_on_current_stream(/*layer_index=*/1);
  });
  auto completion =
      std::async(std::launch::async, [&] { return ready->synchronize_all(); });
  ready->abort();
  EXPECT_FALSE(consumer.get());
  EXPECT_FALSE(completion.get());
}

}  // namespace
}  // namespace xllm

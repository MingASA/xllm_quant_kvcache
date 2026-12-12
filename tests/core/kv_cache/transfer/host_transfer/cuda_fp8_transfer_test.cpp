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
#include <utility>

#include "core/kv_cache/storage/host_page_aligned_region.h"
#include "core/kv_cache/transfer/host_transfer/transfer.h"
#include "core/platform/device.h"
#include "core/platform/layer_synchronizer.h"
#include "core/platform/platform.h"

namespace xllm {
namespace {

TEST(CUDAHostKVTest, RestoresIndependentFP8PagesAfterDeviceReuse) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP() << "CUDA device required for Host KV transfer.";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  auto producer = device.get_stream_from_pool();
  const auto guard = producer->set_stream_guard();

  constexpr int64_t kLayers = 3;
  constexpr int64_t kPageBytes = 16 * 2 * 128;
  HostPageAlignedRegion key_region;
  HostPageAlignedRegion value_region;
  HostKVGroupLayout group;
  group.group_id = 0;
  for (const KVCacheTensorRole::Value role :
       {KVCacheTensorRole::KEY, KVCacheTensorRole::VALUE}) {
    auto& host = group.host_roles[role];
    create_host_page_aligned_tensor(
        {8, kLayers, 16, 2, 128},
        torch::kFloat8_e4m3fn,
        &host,
        role == KVCacheTensorRole::KEY ? &key_region : &value_region);
    // These mappings are registered directly, outside Torch's pinned pool.
    cudaPointerAttributes attributes{};
    ASSERT_EQ(cudaPointerGetAttributes(&attributes, host.data_ptr()),
              cudaSuccess);
    ASSERT_EQ(attributes.type, cudaMemoryTypeHost);
    EXPECT_EQ(attributes.hostPointer, host.data_ptr());
    EXPECT_EQ(host.nbytes(), 8 * kLayers * kPageBytes);
  }

  group.layers.reserve(kLayers);
  for (int64_t layer = 0; layer < kLayers; ++layer) {
    HostKVLayerLayout layout{layer, layer, {}};
    for (const KVCacheTensorRole::Value role :
         {KVCacheTensorRole::KEY, KVCacheTensorRole::VALUE}) {
      auto pages = torch::empty(
          {4, 16, 2, 128},
          torch::dtype(torch::kFloat8_e4m3fn).device(device.unwrap()));
      const int64_t base =
          layer * 32 + (role == KVCacheTensorRole::KEY ? 1 : 9);
      pages[0].view(torch::kUInt8).fill_(base);
      pages[1].view(torch::kUInt8).fill_(base + 1);
      layout.device_roles.emplace(role, std::move(pages));
    }
    group.layers.emplace_back(std::move(layout));
  }
  HostKVLayout layout(kLayers, {group}, device.unwrap());
  HostKVTransferConfig config;
  config.layer_copy_batches = kLayers;
  auto transfer =
      create_host_kv_transfer(std::move(layout), device, *producer, config);
  const HostKVRequest offload{{{0, 6, 0}, {0, 3, 1}}};
  ASSERT_TRUE(transfer->offload(offload));
  for (const auto& layer : group.layers) {
    for (const auto& [role, pages] : layer.device_roles) {
      pages.view(torch::kUInt8).fill_(0xff);
    }
  }

  const HostKVRequest restore{{{0, 3, 2}, {0, 6, 1}}};
  auto handle = transfer->prepare_load(restore);
  ASSERT_NE(handle.producer_ready, nullptr);
  ASSERT_TRUE(transfer->load(restore, handle));
  ASSERT_EQ(handle.synchronizer->size(), kLayers);
  auto consumer = device.get_stream_from_pool();
  const auto consumer_guard = consumer->set_stream_guard();
  for (const auto& layer : group.layers) {
    ASSERT_TRUE(handle.synchronizer->wait_layer_on_current_stream(
        layer.absolute_layer_id));
    for (const auto& [role, pages] : layer.device_roles) {
      const int64_t base = layer.absolute_layer_id * 32 +
                           (role == KVCacheTensorRole::KEY ? 1 : 9);
      const auto bytes = pages.view(torch::kUInt8).cpu();
      EXPECT_TRUE(bytes[0].eq(0xff).all().item<bool>());
      EXPECT_TRUE(bytes[1].eq(base).all().item<bool>());
      EXPECT_TRUE(bytes[2].eq(base + 1).all().item<bool>());
      EXPECT_TRUE(bytes[3].eq(0xff).all().item<bool>());
    }
  }
  ASSERT_TRUE(handle.synchronizer->synchronize_all());
}

}  // namespace
}  // namespace xllm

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

#include "core/kv_cache/storage/host_cache_layout.h"

#include <gtest/gtest.h>

#include "core/platform/platform.h"

namespace xllm {
namespace {

TEST(HostCacheLayoutTest, CUDAFP8RequiresALocalPrefixCache) {
  HostCacheValidationOptions options;
  options.device_block_count = 16;
  options.host_blocks_factor = 1.5;
  options.kv_cache_dtype = "fp8_e4m3";
  options.supports_host_kv_offload =
      Platform::supports_host_kv_offload(options.kv_cache_dtype);
  ASSERT_FALSE(validate_host_cache_options(options).has_value());

  options.enable_kvcache_store = true;
  EXPECT_TRUE(validate_host_cache_options(options).has_value());
  options.enable_kvcache_store = false;
  options.enable_disagg_pd = true;
  EXPECT_TRUE(validate_host_cache_options(options).has_value());
  options.enable_disagg_pd = false;
  options.enable_prefix_cache = false;
  EXPECT_TRUE(validate_host_cache_options(options).has_value());
}

TEST(HostCacheLayoutTest, CUDAFP8PreservesOtherCacheRestrictions) {
  HostCacheValidationOptions options;
  options.device_block_count = 16;
  options.host_blocks_factor = 1.5;
  for (const char* dtype : {"int8", "auto"}) {
    options.kv_cache_dtype = dtype;
    options.supports_host_kv_offload =
        Platform::supports_host_kv_offload(dtype);
    EXPECT_TRUE(validate_host_cache_options(options).has_value());
  }
}

}  // namespace
}  // namespace xllm

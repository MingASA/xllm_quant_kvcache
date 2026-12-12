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

#include "core/distributed_runtime/spawn_worker_protocol.h"

#include <gtest/gtest.h>

#if defined(XLLM_SPAWN_WORKER)
#include <unistd.h>

#include <array>
#endif

#include <limits>

namespace xllm::spawn_worker_protocol {
namespace {

TEST(SpawnWorkerProtocolTest, RejectsMalformedIntegers) {
  EXPECT_EQ(parse_int32(/*text=*/"2147483647"),
            std::numeric_limits<int32_t>::max());
  for (const char* text : {"1x", "", " 1", "2147483648"}) {
    EXPECT_FALSE(parse_int32(text)) << text;
  }
}

#if defined(XLLM_SPAWN_WORKER)
TEST(SpawnWorkerProtocolTest, ChecksFp8PageSizeBeforeWorkerStartup) {
  // Let the real worker parse a valid indexer format and an invalid FP8
  // page size. Validation must happen before topology or device setup.
  char executable[] = XLLM_SPAWN_WORKER;
  char zero[] = "0";
  char block_size[] = "8";
  char worker_type[] = "LLM";
  char indexer_dtype[] = "auto";
  char cache_dtype[] = "fp8_e4m3";
  std::array<char*, kArgumentCount + 1> args;
  args.fill(zero);
  args[0] = executable;
  args[6] = block_size;
  args[12] = worker_type;
  args[kIndexerCacheDtypeArgumentIndex] = indexer_dtype;
  args[kKvCacheDtypeArgumentIndex] = cache_dtype;
  args.back() = nullptr;
  EXPECT_DEATH(execv(executable, args.data()), "FP8 XQA requires block_size");
}
#endif

}  // namespace
}  // namespace xllm::spawn_worker_protocol

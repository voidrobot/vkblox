// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "qublox/vulkan/vk_context.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

int main() {
  try {
    qublox::vk::ContextOptions opts{};
    opts.enable_validation = true;
    qublox::vk::VulkanContext ctx(opts);

    std::cout << "[test_vk_smoke] Active device: " << ctx.device_info().device_name
              << " (" << qublox::vk::device_type_to_string(ctx.device_info().device_type) << ")"
              << ", validation=" << (ctx.validation_enabled() ? "ON" : "OFF") << "\n";

    // 1. SSBO copy smoke test (1 MiB = 65,536 uvec4)
    {
      constexpr uint32_t kNumVec4 = 65536u;
      constexpr size_t kBytes = static_cast<size_t>(kNumVec4) * 16u;
      auto src = ctx.create_storage_buffer(kBytes, true);
      auto dst = ctx.create_storage_buffer(kBytes, true);

      auto* s = static_cast<uint32_t*>(src.mapped);
      for (size_t i = 0; i < kBytes / 4; ++i) {
        s[i] = static_cast<uint32_t>(i ^ 0xA5A55A5Au);
      }
      std::memset(dst.mapped, 0, kBytes);

      auto pipe = ctx.create_compute_pipeline(
          qublox::vk::resolve_shader_path("benchmarks/ssbo_copy.comp.spv"),
          2,
          sizeof(uint32_t));
      ctx.dispatch_sync(pipe, {&src, &dst}, &kNumVec4, sizeof(kNumVec4), (kNumVec4 + 255u) / 256u);

      const auto* d = static_cast<const uint32_t*>(dst.mapped);
      for (size_t i = 0; i < kBytes / 4; ++i) {
        if (d[i] != s[i]) {
          std::cerr << "[FAIL] ssbo_copy mismatch at index " << i << "\n";
          return 1;
        }
      }

      ctx.destroy_compute_pipeline(pipe);
      ctx.destroy_buffer(dst);
      ctx.destroy_buffer(src);
      std::cout << "[PASS] ssbo_copy (1 MiB)\n";
    }

    // 2. Atomic CAS smoke test
    {
      struct PushConstants {
        uint32_t num_threads;
        uint32_t bucket_mask;
        uint32_t iterations;
      } pc{4096u, 1023u, 4u};

      auto table = ctx.create_storage_buffer(1024u * sizeof(uint32_t), true);
      auto stats = ctx.create_storage_buffer(2u * sizeof(uint32_t), true);
      std::memset(table.mapped, 0, table.size);
      std::memset(stats.mapped, 0, stats.size);

      auto pipe = ctx.create_compute_pipeline(
          qublox::vk::resolve_shader_path("benchmarks/atomic_cas.comp.spv"),
          2,
          sizeof(PushConstants));
      ctx.dispatch_sync(pipe, {&table, &stats}, &pc, sizeof(pc), (pc.num_threads + 255u) / 256u);

      const auto* st = static_cast<const uint32_t*>(stats.mapped);
      const auto* slots = static_cast<const uint32_t*>(table.mapped);
      uint64_t sum = 0;
      for (uint32_t i = 0; i < 1024u; ++i) {
        sum += slots[i];
      }
      const uint64_t expected = static_cast<uint64_t>(pc.num_threads) * pc.iterations;
      if (st[0] != expected || sum != expected) {
        std::cerr << "[FAIL] atomic_cas expected=" << expected
                  << " completed=" << st[0] << " sum=" << sum << "\n";
        return 1;
      }

      const uint32_t retries = st[1];
      ctx.destroy_compute_pipeline(pipe);
      ctx.destroy_buffer(stats);
      ctx.destroy_buffer(table);
      std::cout << "[PASS] atomic_cas (16,384 ops, retries=" << retries << ")\n";
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] Exception: " << e.what() << "\n";
    return 1;
  }
}

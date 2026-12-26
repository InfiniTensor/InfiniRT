// Count physical dispatches without replacing the allocator or simulating
// success. A logical release need not be a native free, even after a handoff.
#include <infini/rt/device_guard.h>
#include <infini/rt/extensions.h>
#include <infini/rt/memory_manager.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>

#include "../src/native_memory.h"
#include "device_probe.h"

namespace {

using namespace infini::rt;
namespace r = infini::rt::runtime;
using Backend = r::generated_detail::DefaultErrorRuntime;
using Policy = MemoryPoolPolicy;

struct Calls {
  unsigned alloc = 0, release = 0, async_alloc = 0, async_release = 0;
};

Calls calls;

}  // namespace

namespace infini::rt::runtime {

Error NativeMalloc(void** ptr, std::size_t bytes) {
  ++calls.alloc;
  return static_cast<Error>(Backend::Malloc(ptr, bytes));
}

Error NativeFree(void* ptr) {
  ++calls.release;
  return static_cast<Error>(Backend::Free(ptr));
}

Error NativeMallocAsync(void** ptr, std::size_t bytes, Stream stream) {
  ++calls.async_alloc;
  return static_cast<Error>(Backend::MallocAsync(
      ptr, bytes, reinterpret_cast<Backend::Stream>(stream)));
}

Error NativeFreeAsync(void* ptr, Stream stream) {
  ++calls.async_release;
  return static_cast<Error>(
      Backend::FreeAsync(ptr, reinterpret_cast<Backend::Stream>(stream)));
}

}  // namespace infini::rt::runtime

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void exercise(Device device, Policy policy, r::Stream a, r::Stream b) {
  constexpr std::size_t bytes = 1 << 20;
  const bool direct = policy == Policy::Direct;
  const bool arena = policy == Policy::Arena;
  const bool async = !direct && r::GetExtensionCapabilities().async_allocation;
  MemoryPoolOptions options{policy};
  if (arena) options.capacity_bytes = bytes;
  // Avoid extra padding probes on the host.
  options.alignment_bytes = alignof(std::max_align_t);
  calls = {};
  auto expect = [&](unsigned allocations, unsigned frees) {
    check(calls.alloc == (async ? 0 : allocations) &&
              calls.async_alloc == (async ? allocations : 0),
          "unexpected backing allocation dispatch");
    check(calls.release == (async ? 0 : frees) &&
              calls.async_release == (async ? frees : 0),
          "unexpected backing free dispatch");
  };
  unsigned logical = 0;
  {
    MemoryManager manager(device, options);
    auto writer = manager.bind(a);
    auto reader = manager.bind(b);
    auto fill = [&](void* ptr, int value) {
      auto status = a ? r::MemsetAsync(ptr, value, bytes, a)
                      : r::Memset(ptr, value, bytes);
      check(status == r::kSuccess, "workspace fill failed");
    };
    void* data = nullptr;
    check(r::MallocHost(&data, bytes) == r::kSuccess, "host allocation failed");
    std::shared_ptr<void> host(data, [](void* p) { r::FreeHost(p); });
    {
      auto view = [&] {
        auto block = writer.allocate(bytes);
        fill(block.mutable_data(), 0x5a);
        return block.region(1, bytes - 2);
      }();
      manager.trim();
      expect(1, 0);
      check(writer.stats().live_bytes == bytes, "lost aliased allocation");
      view.record_stream(b);
      auto status = b ? r::MemcpyAsync(data, view.data(), view.capacity(),
                                       r::kMemcpyDeviceToHost, b)
                      : r::Memcpy(data, view.data(), view.capacity(),
                                  r::kMemcpyDeviceToHost);
      check(status == r::kSuccess, "reader copy failed");
    }
    expect(1, direct ? 1 : 0);
    // The next writer must join the outstanding reader before overwriting
    // the same extent. Do not introduce a host fence until both submissions.
    auto* reused = writer.allocate_raw(bytes);
    fill(reused, 0xa5);
    writer.release(reused);
    logical += 2;
    check(r::StreamSynchronize(b) == r::kSuccess, "reader sync failed");
    auto* first = static_cast<unsigned char*>(host.get());
    check(std::all_of(first, first + bytes - 2,
                      [](auto value) { return value == 0x5a; }),
          "premature reuse of a reader's workspace");

    // Alternate raw and shared owners and split/rejoin the warmed extent.
    for (auto n : {bytes, bytes / 4, bytes - 1, bytes / 2, bytes}) {
      auto* p = reader.allocate_raw(n);
      reader.release(p);
      auto lease = reader.allocate_shared(n);
      check(lease != nullptr, "empty shared allocation");
      logical += 2;
    }
    expect(direct ? logical : 1, direct ? logical : 0);
    auto s = manager.stats();
    check(!s.active_allocations && !s.requested_bytes &&
              s.peak_bytes == bytes && s.largest_free == (direct ? 0 : bytes),
          "incorrect workspace accounting");
    manager.trim();
    expect(direct ? logical : 1, direct ? logical : (arena ? 0 : 1));
    check(manager.stats().free_bytes == (arena ? bytes : 0),
          "unexpected cached bytes after trim");
    auto next = writer.allocate_shared(bytes);
    check(next != nullptr, "checkout after trim failed");
    ++logical;
  }
  const unsigned segments = direct ? logical : (arena ? 1 : 2);
  expect(segments, segments);
}

}  // namespace

int main() {
  Device device(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(device.type())) return status;
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream a{}, b{};
  check(r::StreamCreate(&a) == r::kSuccess &&
            r::StreamCreate(&b) == r::kSuccess,
        "stream creation failed");
  for (auto policy : {Policy::Direct, Policy::OnDemand, Policy::Arena})
    exercise(device, policy, a, b);
  check(r::StreamDestroy(b) == r::kSuccess &&
            r::StreamDestroy(a) == r::kSuccess,
        "stream destruction failed");
}

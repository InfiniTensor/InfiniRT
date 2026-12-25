#pragma once

#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/tensor.h>

#include <memory>
#include <string>
#include <utility>

namespace infini::rt {

// One instance per manager. Implementations must be thread-safe. Return a
// new owning lease for each positive request. Its final, nonthrowing deleter
// must retire the allocation on the original device and stream, even if the
// final owner is dropped by another thread. The manager keeps the strategy
// alive through that deleter. No global registration or policy ID is needed.
class MemoryStrategy {
 public:
  virtual ~MemoryStrategy() = default;
  virtual std::shared_ptr<std::byte> allocate(std::size_t bytes,
                                              runtime::Stream stream,
                                              AllocationLifetime lifetime) = 0;
  virtual std::size_t alignment_bytes() const noexcept { return 1; }
  virtual MemoryPoolStats stats() const { return {}; }
  virtual void trim() {}
  // Required if the implementation retains dependencies on borrowed streams.
  virtual void retire_stream(runtime::Stream) {}
};

// Optional extension. The strategy must order the complete allocation and
// retire its dependencies before reuse, including after the last alias dies.
class StreamOrderedStrategy : public MemoryStrategy {
 public:
  virtual void record_stream(std::byte* base, runtime::Stream, Access) = 0;
};

struct MemoryClientStats {
  std::size_t live_bytes = 0;  // Requested bytes, excluding padding.
  std::size_t peak_bytes = 0;
  std::size_t live_allocations = 0;
  std::size_t failures = 0;
};

class MemoryManager;

// A client binds a framework to a strategy and a borrowed stream. Copies
// share identity, accounting and raw ownership. Bind again for a new client.
// Join foreign work before release. Keep the stream live through retirement.
class MemoryClient final : public StreamBoundAllocator {
 public:
  Device device() const noexcept;
  runtime::Stream allocation_stream() const noexcept override;
  const std::string& name() const noexcept;
  MemoryClientStats stats() const;
  Tensor empty(Layout layout) {
    return Tensor::empty(device(), std::move(layout), this);
  }
  Storage allocate(std::size_t bytes) { return allocate(device(), bytes); }
  Storage allocate(Device device, std::size_t bytes) override;
  std::shared_ptr<std::byte> allocate_shared(std::size_t bytes) const;
  // Use these for frameworks with paired allocation/free callbacks. Keep
  // a copy of this client until every raw pointer has been released.
  std::byte* allocate_raw(std::size_t bytes) const;
  void release(void* address) const;

 private:
  friend class MemoryManager;
  struct State;
  explicit MemoryClient(std::shared_ptr<State>);
  std::shared_ptr<State> state_;
};

// Explicit managers ignore environment defaults. Arena managers on the same
// device and native context share a reservation. Other strategies are private
// to the manager and its copies. A manager never changes an existing binding.
class MemoryManager {
 public:
  explicit MemoryManager(Device, MemoryPoolOptions = {});
  // Policy selected by Tensor::empty without an allocator and runtime::Malloc.
  static MemoryPoolPolicy default_policy(Device::Type);
  // An injected strategy has no built-in policy identifier.
  std::optional<MemoryPoolPolicy> policy() const noexcept;
  bool supports_stream_handoff() const noexcept;
  static MemoryManager custom(Device, std::unique_ptr<MemoryStrategy>);
  MemoryClient bind(runtime::Stream stream) const {
    return bind("default", stream);
  }
  MemoryClient bind(std::string name, runtime::Stream stream,
                    AllocationLifetime lifetime = AllocationLifetime::Temporary,
                    std::size_t limit_bytes = 0) const;
  Device device() const noexcept;
  std::size_t alignment_bytes() const noexcept;
  MemoryPoolStats stats() const;
  void trim() const;
  void retire_stream(runtime::Stream stream) const;

 private:
  friend class MemoryClient;
  struct State;
  explicit MemoryManager(std::shared_ptr<State>);
  std::shared_ptr<State> state_;
};
}  // namespace infini::rt

#ifndef INFINI_RT_STREAM_MEMORY_POOL_H_
#define INFINI_RT_STREAM_MEMORY_POOL_H_

#include <infini/rt/memory_pool_types.h>
#include <infini/rt/storage.h>

#include <cstddef>
#include <functional>
#include <memory>

namespace infini::rt {

// Block reuse and capture retention, independent of models/requests. The pool
// owns one ordinary execution stream; consumers borrow stream(), never destroy
// it. Raw allocation pointers require a live pool or a committed pin lease.
// Reuse/deallocation is ordered on this stream by the caller. A foreign-thread
// release must first prove completion; uses on other streams must be joined.
class StreamMemoryPool final : public StreamBoundAllocator {
  struct State;
  struct PinState;
  struct Lease;
  friend class Storage;

 public:
  using MemoryPressureHandler = std::function<void()>;
  class PinLease {
   public:
    ~PinLease() noexcept;
    PinLease(const PinLease&) = delete;
    PinLease& operator=(const PinLease&) = delete;

   private:
    friend class StreamMemoryPool;
    explicit PinLease(std::shared_ptr<PinState> state) noexcept;
    std::shared_ptr<PinState> state_;
  };

  explicit StreamMemoryPool(Device device);
  StreamMemoryPool(Device device, MemoryPoolPolicy policy);
  // Explicit alignment must match an existing shared Arena.
  struct Alignment {
    std::size_t bytes;
  };
  StreamMemoryPool(Device device, Alignment alignment);
  std::size_t alignment_bytes() const noexcept;
  ~StreamMemoryPool() noexcept override;
  StreamMemoryPool(const StreamMemoryPool&) = delete;
  StreamMemoryPool& operator=(const StreamMemoryPool&) = delete;

  Device device() const;
  runtime::Stream stream() const;
  runtime::Stream allocation_stream() const noexcept override;
  // Storage retains the stream and pool beyond the handle lifetime. Join
  // foreign streams before dropping the last owner. Never free its raw data.
  Storage allocate(Device device, std::size_t bytes) override;
  // During native CUDA stream capture, only cached blocks may be reused.
  // Preallocate before capture; a cache miss throws without invalidating it.
  std::byte* allocate(std::size_t size);
  // Orders backing allocation before work on consumer_stream on this device.
  // The caller still joins all uses before releasing the block.
  std::byte* allocate_on_stream(std::size_t size,
                                runtime::Stream consumer_stream);
  // On a recognized backing-allocation OOM, release completed consumer owners
  // outside pool locks, trim unused/unpinned blocks and retry allocation once.
  // The handler must only reclaim resources, never submit application work.
  // Capture/pin transactions and unrelated runtime errors are not recovered.
  std::byte* allocate_on_stream(std::size_t size,
                                runtime::Stream consumer_stream,
                                const MemoryPressureHandler& reclaim);
  std::byte* allocate_exact(std::size_t size);
  // Snapshot for a caller that serializes access to this allocation. It
  // neither reserves the block nor observes work on other streams. Join all
  // external users before relying on same-stream ordering.
  bool can_reuse_queued(std::byte*, runtime::Stream,
                        const runtime::GraphContext&) const;
  void deallocate(std::byte* ptr);
  // Retain before final release. Returns the aligned slice size.
  std::size_t retain_allocation(void* ptr);

  void begin_pin_mode();
  std::shared_ptr<PinLease> commit_pin_mode();
  void cancel_pin_mode();
  // True if the logical allocation predates this pin transaction.
  bool retain_for_capture(void* ptr);
  std::size_t pinned_bytes();
  PoolFreeDiagnostics free_diagnostics() const;
  // A failure before calling the native free leaves the block retryable.
  // After an ambiguous free, trim continues to report the uncertainty
  // even when it has successfully reclaimed all other unused blocks.
  void trim();

 private:
  std::byte* allocate_with_retry_(std::size_t, runtime::Stream,
                                  const MemoryPressureHandler&, bool exact);
  std::shared_ptr<State> state_;
};

}  // namespace infini::rt
#endif

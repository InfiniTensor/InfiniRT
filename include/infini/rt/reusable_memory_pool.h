#ifndef INFINI_RT_REUSABLE_MEMORY_POOL_H_
#define INFINI_RT_REUSABLE_MEMORY_POOL_H_

#include <infini/rt.h>

#include <cstddef>
#include <functional>
#include <memory>

namespace infini::rt {

class MultiStreamMemoryPool;

// Block reuse and capture retention, independent of models/requests. The pool
// owns one ordinary execution stream; consumers borrow stream(), never destroy
// it. Raw allocation pointers require a live pool or a committed pin lease.
// Reuse/deallocation is ordered on this stream by the caller. A foreign-thread
// release must first prove completion; uses on other streams must be joined.
class ReusableMemoryPool {
  struct State;
  struct PinState;

 public:
  using MemoryPressureHandler = std::function<void()>;
  class PinLease {
   public:
    ~PinLease() noexcept;
    PinLease(const PinLease&) = delete;
    PinLease& operator=(const PinLease&) = delete;

   private:
    friend class ReusableMemoryPool;
    explicit PinLease(std::shared_ptr<PinState> state) noexcept;
    std::shared_ptr<PinState> state_;
  };

  explicit ReusableMemoryPool(Device device);
  ~ReusableMemoryPool() noexcept;
  ReusableMemoryPool(const ReusableMemoryPool&) = delete;
  ReusableMemoryPool& operator=(const ReusableMemoryPool&) = delete;

  Device device() const;
  runtime::Stream stream() const;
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
  bool can_reuse_queued(std::byte*, runtime::Stream,
                        const runtime::GraphContext&) const;
  void deallocate(std::byte* ptr);
  // Retain an additional logical owner and return the physical block size.
  std::size_t retain_allocation(void* ptr);

  void begin_pin_mode();
  std::shared_ptr<PinLease> commit_pin_mode();
  void cancel_pin_mode();
  // True if the logical allocation predates this pin transaction.
  bool retain_for_capture(void* ptr);
  std::size_t pinned_bytes();
  void trim();

 private:
  friend class MultiStreamMemoryPool;
  // Multi-stream callers need new blocks to be ready on the calling stream.
  enum class Growth { PoolStream, Synchronous };
  ReusableMemoryPool(Device device, Growth growth);
  // The eager multi-stream pool holds its device guard and checks capture.
  std::byte* try_allocate_cached_(std::size_t size);
  std::shared_ptr<State> state_;
};

}  // namespace infini::rt
#endif

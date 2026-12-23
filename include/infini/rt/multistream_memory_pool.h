#ifndef INFINI_RT_MULTISTREAM_MEMORY_POOL_H_
#define INFINI_RT_MULTISTREAM_MEMORY_POOL_H_

#include <infini/rt.h>
#include <infini/rt/reusable_memory_pool.h>

#include <cstddef>
#include <memory>

namespace infini::rt {

// Thread-safe eager pool for one device/context. Use explicit live streams
// from this context (null on CPU). Keep streams and context alive through
// trim or final pool/owner destruction. Serialize capture transitions with
// pool calls. Without native capture queries, exclude native captures.
// Submit all uses before release or exclusive handoff. Dependencies are
// inserted at handoff, so do not queue work waiting for that handoff first.
class MultiStreamMemoryPool {
 public:
  explicit MultiStreamMemoryPool(Device device);

  ~MultiStreamMemoryPool() noexcept;

  MultiStreamMemoryPool(const MultiStreamMemoryPool&) = delete;

  MultiStreamMemoryPool& operator=(const MultiStreamMemoryPool&) = delete;

  // The allocation stream is automatically recorded. Zero bytes returns null.
  std::byte* allocate(std::size_t bytes, runtime::Stream stream);

  // Hold this owner in Resources for the entire lifetime of a captured
  // graph. The final alias retires the allocation, even on another thread.
  std::shared_ptr<std::byte> allocate_shared(std::size_t bytes,
                                             runtime::Stream stream);

  // Register a reader before its first use, after submitting producer
  // writes. Readers may overlap. Re-registering a reader is a no-op.
  void record_use(std::byte* ptr, runtime::Stream stream);

  // Join outstanding readers and the producer before exclusive access.
  // This starts a new epoch, including when re-acquiring the original stream.
  void acquire(std::byte* ptr, runtime::Stream stream);

  // Logical release of a raw allocation. No work may use it afterwards.
  // Null is a no-op. Never release a pointer from allocate_shared manually.
  void release(std::byte* ptr);

  // Wait for retired allocations and return unused backing blocks. Live
  // allocations stay valid. Release all raw allocations before destruction.
  void trim();

  // Failures whose release status could not be established by the SDK.
  PoolFreeDiagnostics free_diagnostics() const;

 private:
  struct State;

  std::unique_ptr<State> state_;
};

}  // namespace infini::rt

#endif  // INFINI_RT_MULTISTREAM_MEMORY_POOL_H_

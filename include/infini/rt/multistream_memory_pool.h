#ifndef INFINI_RT_MULTISTREAM_MEMORY_POOL_H_
#define INFINI_RT_MULTISTREAM_MEMORY_POOL_H_

#include <infini/rt.h>

#include <cstddef>
#include <memory>

namespace infini::rt {

// An eager memory pool for one device. Pass explicit, live streams belonging to
// that device (null for synchronous CPU). Keep them alive until all allocations
// using them are released and trim() or pool destruction completes.
// The caller orders producer/consumer work and submits all uses before release.
// Serialize capture transitions with pool operations on all recorded streams.
// Collection may reject a captured historical stream. Retry after capture.
// On backends without capture queries, keep native captures outside pool use.
class MultiStreamMemoryPool {
 public:
  explicit MultiStreamMemoryPool(Device device);

  ~MultiStreamMemoryPool() noexcept;

  MultiStreamMemoryPool(const MultiStreamMemoryPool&) = delete;

  MultiStreamMemoryPool& operator=(const MultiStreamMemoryPool&) = delete;

  // The allocation stream is automatically recorded. Zero bytes returns null.
  std::byte* allocate(std::size_t bytes, runtime::Stream stream);

  void record_use(std::byte* ptr, runtime::Stream stream);

  // Use of the pointer after release is invalid. Null is a no-op.
  void release(std::byte* ptr);

  // Wait for retired allocations and return unused backing blocks. Live
  // allocations stay valid. Release all live allocations before destruction.
  void trim();

 private:
  struct State;

  std::unique_ptr<State> state_;
};

}  // namespace infini::rt

#endif  // INFINI_RT_MULTISTREAM_MEMORY_POOL_H_

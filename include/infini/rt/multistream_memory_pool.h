#ifndef INFINI_RT_MULTISTREAM_MEMORY_POOL_H_
#define INFINI_RT_MULTISTREAM_MEMORY_POOL_H_

#include <infini/rt.h>
#include <infini/rt/memory_pool_types.h>
#include <infini/rt/storage.h>

#include <cstddef>
#include <memory>
#include <optional>

namespace infini::rt {

namespace detail {
struct RuntimeMemory;
struct RawPoolClient;
}  // namespace detail
// LocalFirst keeps the last cached native block local when growing is
// possible. AllowHandoff prefers migration over consuming untouched space.
enum class StreamReuse { Automatic, LocalFirst, AllowHandoff };
enum class AllocationLifetime { Temporary, Persistent };

struct MemoryPoolOptions {
  MemoryPoolPolicy policy = MemoryPoolPolicy::Arena;
  // One Arena per device and native context. Default handles join the
  // configured Arena. Explicit incompatible configurations are rejected.
  // An explicit capacity overrides the percentage. The reserve is a floor
  // for unclaimed device memory at initialization, not a device quota.
  std::size_t capacity_bytes = 0;
  // Zero selects the automatic target (90% of total, at most 95% of free).
  // Values 1..100 explicitly select a percentage of currently free memory.
  unsigned free_percent = 0;
  std::size_t reserve_bytes = 0;
  // Optional subregion inside the fixed reservation for small temporaries.
  // Zero disables partitioning. Overflow may use the general region.
  std::size_t small_region_bytes = 0;
  std::size_t small_request_limit = 4096;
  StreamReuse reuse = StreamReuse::Automatic;
  // Aggregate Arena ceiling for this device in this runtime. Zero inherits
  // the current ceiling. An explicit ceiling lasts until the last backing
  // retires. Single-stream Arena clients share the charge. Direct, OnDemand and
  // third-party SDK allocations remain external.
  std::size_t device_budget_bytes = 0;
  // Power of two. Unset inherits the shared Arena or defaults to 256 bytes.
  // Direct preserves SDK alignment unless explicitly requested.
  std::optional<std::size_t> alignment_bytes = std::nullopt;
};

struct MemoryPoolStats {
  std::size_t capacity_bytes = 0;
  std::size_t active_bytes = 0;
  std::size_t peak_bytes = 0;
  std::size_t active_allocations = 0;
  std::size_t requested_bytes = 0;  // Live, excluding padding.
  std::size_t ready_bytes = 0;
  std::size_t pending_bytes = 0;  // Indexed, with stream history.
  std::size_t free_bytes =
      0;  // Ready plus pending. Excludes claims in progress.
  std::size_t capacity_misses = 0;
  std::size_t layout_misses = 0;
  std::size_t fragments = 0;
  std::size_t largest_free = 0;
  // Includes other native contexts on this device, once per backing.
  std::size_t device_reserved_bytes = 0;
  std::size_t device_budget_bytes = 0;  // Zero if no ceiling is in effect.
};

// Thread-safe eager pool for one device/context. Use explicit live streams
// from this context (null on CPU). Keep streams and context alive through
// successful retire_stream or final backing destruction. Serialize capture with
// pool calls. Without native capture queries, exclude native captures.
// Submit all uses before release or exclusive handoff. Dependencies are
// inserted at handoff, so do not queue work waiting for that handoff first.
class MultiStreamMemoryPool {
 public:
  explicit MultiStreamMemoryPool(Device device);
  MultiStreamMemoryPool(Device device, MemoryPoolOptions options);
  MemoryPoolStats stats() const;
  // Returns 1 for Direct without an explicit alignment requirement.
  std::size_t alignment_bytes() const noexcept;

  // A stream-bound adapter for Tensor::empty and ExecutionContext::workspace.
  // The returned allocator shares this pool and can outlive this handle.
  std::unique_ptr<Allocator> allocator(
      runtime::Stream stream,
      AllocationLifetime lifetime = AllocationLifetime::Temporary);

  ~MultiStreamMemoryPool() noexcept;

  MultiStreamMemoryPool(const MultiStreamMemoryPool&) = delete;

  MultiStreamMemoryPool& operator=(const MultiStreamMemoryPool&) = delete;

  // The allocation stream is automatically recorded. Zero bytes returns null.
  std::byte* allocate(std::size_t bytes, runtime::Stream stream);

  // Hold this owner in Resources for the entire lifetime of a captured
  // graph. The final alias retires the allocation, even on another thread.
  std::shared_ptr<std::byte> allocate_shared(std::size_t bytes,
                                             runtime::Stream stream);

  std::shared_ptr<std::byte> allocate_shared(std::size_t bytes,
                                             runtime::Stream stream,
                                             AllocationLifetime lifetime);

  // Register a reader before its first use, after submitting producer
  // writes. Readers may overlap. Re-registering a reader is a no-op.
  void record_use(std::byte* ptr, runtime::Stream stream);

  // Join outstanding readers and the producer before exclusive access.
  // This starts a new epoch, including when re-acquiring the original stream.
  void acquire(std::byte* ptr, runtime::Stream stream);

  // Adapter-produced storage and its views order the entire allocation.
  void record_use(const Storage& storage, runtime::Stream stream);
  void acquire(const Storage& storage, runtime::Stream stream);

  // Logical release of a raw allocation. No work may use it afterwards.
  // Null is a no-op. Never release a pointer from allocate_shared manually.
  void release(std::byte* ptr);

  // Wait for retired allocations. Arena keeps the reservation and merges
  // completed fragments. OnDemand returns idle blocks to the SDK. Live
  // allocations stay valid. Release all raw allocations before destruction.
  void trim();

  // Stop submitting on this stream, release its owners and drain associated
  // queues first. Unlike a trim snapshot, this waits for in-flight handoffs,
  // including rollback. New pool operations except release and inspection
  // can be rejected during retirement. Keep the stream alive on failure and
  // retry. Success permits destroying it, without blacklisting its handle.
  void retire_stream(runtime::Stream stream);

  // Failures whose release status could not be established by the SDK.
  PoolFreeDiagnostics free_diagnostics() const;

  // Retry failed final cleanup for this policy and current device context
  // only. Does not trim or close any live pool.
  static runtime::Error retry_cleanup(Device, MemoryPoolPolicy);

 private:
  friend class Storage;
  friend class MemoryClient;
  void use_for_copy(std::byte*, runtime::Stream, Access,
                    const runtime::GraphContext&);
  friend class StreamMemoryPool;
  friend struct detail::RuntimeMemory;
  friend struct detail::RawPoolClient;
  struct State;
  explicit MultiStreamMemoryPool(std::unique_ptr<State>);
  static std::unique_ptr<MultiStreamMemoryPool> client_(
      Device, void* context, runtime::Stream, std::optional<std::size_t>);
  static std::unique_ptr<MultiStreamMemoryPool> stream_client_(
      Device, void*, runtime::Stream, std::optional<std::size_t>,
      bool implicit);
  static runtime::Error retry_policy_(Device, void*, MemoryPoolPolicy);
  void* context_() const;
  static runtime::Error retry_cleanup_(Device, void* context);
  runtime::Stream service_stream_() const;
  void validate_client_stream_(runtime::Stream) const;
  void order_(runtime::Stream, bool);
  std::byte* borrow_(std::size_t, runtime::Stream,
                     std::optional<bool> owned_stream_capture,
                     bool* ready = nullptr);
  void return_slice_(void*, bool ready = false) noexcept;
  void close_client_() noexcept;

  std::unique_ptr<State> state_;
};

}  // namespace infini::rt

#endif  // INFINI_RT_MULTISTREAM_MEMORY_POOL_H_

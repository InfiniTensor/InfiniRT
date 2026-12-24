#include <infini/rt/reusable_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <utility>

namespace infini::rt {
// Keep the old ABI (including nested lease types) without a second allocator.
struct ReusableMemoryPool::State {
  explicit State(Device d) : pool(d) {}
  State(Device d, MemoryPoolPolicy policy) : pool(d, policy) {}
  State(Device d, Alignment a)
      : pool(d, StreamMemoryPool::Alignment{a.bytes}) {}
  StreamMemoryPool pool;
};
struct ReusableMemoryPool::PinState {
  std::shared_ptr<StreamMemoryPool::PinLease> lease;
};

ReusableMemoryPool::PinLease::PinLease(std::shared_ptr<PinState> state) noexcept
    : state_(std::move(state)) {}
ReusableMemoryPool::PinLease::~PinLease() noexcept = default;

ReusableMemoryPool::ReusableMemoryPool(Device d)
    : state_(std::make_shared<State>(d)) {}
ReusableMemoryPool::ReusableMemoryPool(Device d, MemoryPoolPolicy policy)
    : state_(std::make_shared<State>(d, policy)) {}
ReusableMemoryPool::ReusableMemoryPool(Device d, Alignment a)
    : state_(std::make_shared<State>(d, a)) {}
ReusableMemoryPool::~ReusableMemoryPool() noexcept = default;

Device ReusableMemoryPool::device() const { return state_->pool.device(); }
runtime::Stream ReusableMemoryPool::stream() const {
  return state_->pool.stream();
}
std::size_t ReusableMemoryPool::alignment_bytes() const noexcept {
  return state_->pool.alignment_bytes();
}
std::byte* ReusableMemoryPool::allocate(std::size_t size) {
  return state_->pool.allocate(size);
}
std::byte* ReusableMemoryPool::allocate_exact(std::size_t size) {
  return state_->pool.allocate_exact(size);
}
std::byte* ReusableMemoryPool::allocate_on_stream(std::size_t size,
                                                  runtime::Stream consumer) {
  return state_->pool.allocate_on_stream(size, consumer);
}
std::byte* ReusableMemoryPool::allocate_on_stream(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim) {
  return state_->pool.allocate_on_stream(size, consumer, reclaim);
}
std::byte* ReusableMemoryPool::allocate_with_retry_(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim, bool exact) {
  return exact ? allocate_exact(size)
               : allocate_on_stream(size, consumer, reclaim);
}
bool ReusableMemoryPool::can_reuse_queued(
    std::byte* ptr, runtime::Stream s,
    const runtime::GraphContext& created) const {
  return state_->pool.can_reuse_queued(ptr, s, created);
}
void ReusableMemoryPool::deallocate(std::byte* ptr) {
  state_->pool.deallocate(ptr);
}
std::size_t ReusableMemoryPool::retain_allocation(void* ptr) {
  return state_->pool.retain_allocation(ptr);
}
void ReusableMemoryPool::begin_pin_mode() { state_->pool.begin_pin_mode(); }
std::shared_ptr<ReusableMemoryPool::PinLease>
ReusableMemoryPool::commit_pin_mode() {
  auto lease = state_->pool.commit_pin_mode();
  if (!lease) return {};
  auto owner = std::make_shared<PinState>();
  owner->lease = std::move(lease);
  return std::shared_ptr<PinLease>(new PinLease(std::move(owner)));
}
void ReusableMemoryPool::cancel_pin_mode() { state_->pool.cancel_pin_mode(); }
bool ReusableMemoryPool::retain_for_capture(void* ptr) {
  return state_->pool.retain_for_capture(ptr);
}
std::size_t ReusableMemoryPool::pinned_bytes() {
  return state_->pool.pinned_bytes();
}
PoolFreeDiagnostics ReusableMemoryPool::free_diagnostics() const {
  return state_->pool.free_diagnostics();
}
void ReusableMemoryPool::trim() { state_->pool.trim(); }
}  // namespace infini::rt

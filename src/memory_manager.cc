#include <infini/rt/memory_manager.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "capture_scope.h"
#include "device_scope.h"
#include "event_ops.h"
#include "explicit_stream.h"
#include "extension_capabilities.h"
#include "memory_policy.h"
#include "pool_space.h"

namespace infini::rt {
namespace {
using runtime::Stream;
class PoolStrategy final : public MemoryStrategy {
 public:
  PoolStrategy(Device d, MemoryPoolOptions options)
      : pool_(d, options), policy_(options.policy) {}
  std::shared_ptr<std::byte> allocate(std::size_t bytes, Stream stream,
                                      AllocationLifetime lifetime) override {
    return pool_.allocate_shared(bytes, stream, lifetime);
  }
  std::size_t alignment_bytes() const noexcept override {
    return pool_.alignment_bytes();
  }
  MemoryPoolStats stats() const override { return pool_.stats(); }
  void trim() override { pool_.trim(); }
  void retire_stream(Stream stream) override { pool_.retire_stream(stream); }

  MultiStreamMemoryPool pool_;
  MemoryPoolPolicy policy_;
};
}  // namespace

struct MemoryManager::State {
  Device device;
  std::unique_ptr<MemoryStrategy> strategy;
  std::size_t alignment;
  // Built-in pools already validate the device, stream, context and capture.
  // An injected strategy is called only after equivalent eager checks.
  PoolStrategy* builtin;
  runtime::GraphContext context;
  State(Device d, std::unique_ptr<MemoryStrategy> impl)
      : device(d),
        strategy(std::move(impl)),
        builtin(dynamic_cast<PoolStrategy*>(strategy.get())) {
    if (!strategy) throw std::invalid_argument("null memory strategy");
    alignment = strategy->alignment_bytes();
    if (!alignment || (alignment & (alignment - 1)))
      throw std::invalid_argument("invalid strategy alignment");
    if (!builtin) {
      detail::DeviceScope guard(d.type(), d.index(), true);
      context = runtime::AllocationContext(d);
      if (runtime::MemorySupport(d.type()).current_context && !context.valid())
        throw std::invalid_argument("no current allocation context");
    }
  }
  void validate(Stream s, bool stream_operation = true) const {
    if (detail::managed_capture_active())
      throw std::logic_error("memory strategy during capture");
    if (device.type() == Device::Type::kCpu) return;
    const auto caps = runtime::GetExtensionCapabilities();
    if (caps.current_context || caps.stream_context) {
      const auto current = runtime::AllocationContext(device);
      if (!current.valid() || current.context != context.context)
        throw std::invalid_argument("foreign allocation context");
      if (stream_operation && caps.stream_context) {
        auto bound = runtime::PoolContext(s);
        if (!bound.valid() || bound.device != device ||
            bound.context != context.context)
          throw std::invalid_argument("foreign stream");
      }
    }
    if (stream_operation && caps.capture_query) {
      runtime::CaptureState capture;
      detail::Check(runtime::StreamGetCaptureState(s, &capture),
                    "query strategy stream");
      if (capture != runtime::CaptureState::Detached)
        throw std::logic_error("memory strategy on captured stream");
    }
  }
  std::shared_ptr<std::byte> request(std::size_t bytes, Stream stream,
                                     AllocationLifetime lifetime) const {
    if (builtin) return strategy->allocate(bytes, stream, lifetime);
    detail::DeviceScope guard(device.type(), device.index(), true);
    validate(stream);
    auto p = strategy->allocate(bytes, stream, lifetime);
    if (!p || !p.use_count()) throw std::bad_alloc();
    if (reinterpret_cast<std::uintptr_t>(p.get()) % alignment)
      throw std::runtime_error("strategy returned misaligned address");
    return p;
  }
};

struct MemoryClient::State {
  // The account never references the raw table. Otherwise the table's
  // leases would keep their own last client alive.
  struct Account {
    std::shared_ptr<MemoryManager::State> manager;
    std::string name;
    Stream stream;
    AllocationLifetime lifetime;
    std::size_t limit;
    // For unbounded built-in clients the retained manager owns this mutex.
    // Shared leases use the same lock as raw checkouts, including after the
    // last client handle disappears.
    std::mutex local;
    std::mutex* mutex = &local;
    const std::atomic<bool>* parallel = nullptr;
    std::unique_lock<std::mutex> lock() {
      // The switch is serialized by the index mutex. Recheck after
      // acquiring it so a waiter cannot miss the transition.
      if (parallel && parallel->load(std::memory_order_acquire))
        return std::unique_lock<std::mutex>(local);
      std::unique_lock<std::mutex> guard(*mutex);
      if (parallel && parallel->load(std::memory_order_relaxed)) {
        guard.unlock();
        return std::unique_lock<std::mutex>(local);
      }
      return guard;
    }
    std::size_t pending = 0;
    MemoryClientStats counters;
    // Unbounded built-in raw requests are charged under the pool lock.
    // Record failures here even when no quota reservation was needed.
    template <class Allocate>
    auto charge(std::size_t bytes, Allocate allocate) {
      if (bytes) reserve(bytes);
      try {
        auto result = allocate();
        if (bytes) finish(bytes, true);
        return result;
      } catch (...) {
        finish(bytes, false);
        throw;
      }
    }
    void reserve(std::size_t n) {
      auto guard = lock();
      if (n > limit - counters.live_bytes - pending) {
        ++counters.failures;
        throw std::bad_alloc();
      }
      pending += n;
    }
    void finish(std::size_t n, bool success) noexcept {
      auto guard = lock();
      pending -= n;
      if (!success) {
        ++counters.failures;
        return;
      }
      counters.live_bytes += n;
      ++counters.live_allocations;
      counters.peak_bytes = std::max(counters.peak_bytes, counters.live_bytes);
    }
    void retire(std::size_t n) noexcept {
      auto guard = lock();
      counters.live_bytes -= n;
      --counters.live_allocations;
    }
  };
  struct Lease {
    std::shared_ptr<Account> account;
    std::shared_ptr<std::byte> owner;
    std::size_t bytes = 0;
    ~Lease() {
      if (!bytes) return;
      owner.reset();  // Never call a strategy with an accounting lock held.
      account->retire(bytes);
    }
  };
  std::shared_ptr<Account> account = std::make_shared<Account>();
  detail::RawPoolClient builtin;
  std::mutex mutex;
  std::unordered_map<void*, std::shared_ptr<std::byte>> raw;
};

MemoryPoolPolicy MemoryManager::default_policy(Device::Type type) {
  return type == Device::Type::kCpu ? MemoryPoolPolicy::Direct
                                    : detail::DefaultMemoryOptions(type).policy;
}
std::optional<MemoryPoolPolicy> MemoryManager::policy() const noexcept {
  if (!state_->builtin) return std::nullopt;
  return state_->builtin->policy_;
}
bool MemoryManager::supports_stream_handoff() const noexcept {
  return state_->builtin ||
         dynamic_cast<StreamOrderedStrategy*>(state_->strategy.get());
}

MemoryManager::MemoryManager(Device d, MemoryPoolOptions options)
    : state_(std::make_shared<State>(
          d, std::make_unique<PoolStrategy>(d, options))) {}
MemoryManager::MemoryManager(std::shared_ptr<State> s) : state_(std::move(s)) {}
MemoryManager MemoryManager::custom(Device d,
                                    std::unique_ptr<MemoryStrategy> impl) {
  return MemoryManager(std::make_shared<State>(d, std::move(impl)));
}
Device MemoryManager::device() const noexcept { return state_->device; }
std::size_t MemoryManager::alignment_bytes() const noexcept {
  return state_->alignment;
}
MemoryPoolStats MemoryManager::stats() const {
  return state_->strategy->stats();
}
void MemoryManager::trim() const {
  detail::DeviceScope guard(device().type(), device().index(), true);
  if (detail::managed_capture_active())
    throw std::logic_error("trim during capture");
  if (!state_->builtin) state_->validate({}, false);
  state_->strategy->trim();
}
void MemoryManager::retire_stream(Stream stream) const {
  detail::RequireExplicitStream(device(), stream);
  detail::DeviceScope guard(device().type(), device().index(), true);
  if (!state_->builtin) state_->validate(stream);
  state_->strategy->retire_stream(stream);
}

MemoryClient MemoryManager::bind(std::string name, Stream s,
                                 AllocationLifetime lifetime,
                                 std::size_t limit) const {
  detail::RequireExplicitStream(device(), s);
  if (name.empty() || (lifetime != AllocationLifetime::Temporary &&
                       lifetime != AllocationLifetime::Persistent))
    throw std::invalid_argument("invalid memory client");
  auto client = std::make_shared<MemoryClient::State>();
  auto& a = *client->account;
  a.manager = state_;
  if (state_->builtin) {
    client->builtin.pool = &state_->builtin->pool_;
    client->builtin.account_mutex = &a.local;
    if (!limit) {
      a.mutex = &client->builtin.mutex();
      a.parallel = client->builtin.parallel_mode();
      client->builtin.inline_stats = &a.counters;
    }
  }
  a.name = std::move(name);
  a.stream = s;
  a.lifetime = lifetime;
  a.limit = limit ? limit : SIZE_MAX;
  return MemoryClient(std::move(client));
}

MemoryClient::MemoryClient(std::shared_ptr<State> s) : state_(std::move(s)) {}
Device MemoryClient::device() const noexcept {
  return state_->account->manager->device;
}
Stream MemoryClient::allocation_stream() const noexcept {
  return state_->account->stream;
}
const std::string& MemoryClient::name() const noexcept {
  return state_->account->name;
}
MemoryClientStats MemoryClient::stats() const {
  auto& a = *state_->account;
  auto guard = a.lock();
  return a.counters;
}

std::shared_ptr<std::byte> MemoryClient::allocate_shared(
    std::size_t bytes) const {
  if (!bytes) return {};
  auto& a = *state_->account;
  return a.charge(bytes, [&] {
    auto lease = std::make_shared<State::Lease>();
    lease->account = state_->account;
    lease->owner = a.manager->request(bytes, a.stream, a.lifetime);
    lease->bytes = bytes;
    return std::shared_ptr<std::byte>(lease, lease->owner.get());
  });
}

Storage MemoryClient::allocate(Device d, std::size_t bytes) {
  if (d != device()) throw std::invalid_argument("allocator device mismatch");
  auto& a = *state_->account;
  if (!bytes) {
    if (auto* pool = state_->builtin.pool)
      return pool->allocator(a.stream, a.lifetime)->allocate(d, 0);
    return Storage::import(
        d, nullptr, 0, state_->account,
        d.type() == Device::Type::kCpu ? MemoryKind::Host : MemoryKind::Device);
  }
  auto allocation = a.charge(
      bytes, [&] { return a.manager->request(bytes, a.stream, a.lifetime); });
  auto* base = allocation.get();
  // Keep the strategy alive and route stream transitions to the exact
  // instance that issued the allocation. No global address lookup.
  std::shared_ptr<std::byte> owner(
      base,
      detail::ClientLease{
          state_->account, std::move(allocation), bytes,
          [](void* account, std::size_t n) noexcept {
            static_cast<State::Account*>(account)->retire(n);
          },
          [](void* account, Device device, std::byte* ptr, Stream s,
             Access access, const runtime::GraphContext* copy) {
            auto& a = *static_cast<State::Account*>(account);
            auto& m = *a.manager;
            if (device != m.device)
              throw std::invalid_argument("foreign allocation device");
            if (m.builtin) {
              auto& pool = m.builtin->pool_;
              if (copy)
                pool.use_for_copy(ptr, s, access, *copy);
              else if (access == Access::ReadWrite)
                pool.acquire(ptr, s);
              else
                pool.record_use(ptr, s);
              return;
            }
            detail::DeviceScope guard(device.type(), device.index(), true);
            m.validate(s);
            if (auto* ordered =
                    dynamic_cast<StreamOrderedStrategy*>(m.strategy.get()))
              ordered->record_stream(ptr, s, access);
            else if (a.stream != s)
              throw std::logic_error(
                  "strategy does not support stream handoff");
          }});
  return Storage::import(
      d, base, bytes, std::move(owner),
      d.type() == Device::Type::kCpu ? MemoryKind::Host : MemoryKind::Device);
}

std::byte* MemoryClient::allocate_raw(std::size_t bytes) const {
  if (!bytes) return nullptr;
  if (state_->builtin.pool) {
    auto& a = *state_->account;
    return a.charge(state_->builtin.inline_stats ? 0 : bytes, [&] {
      return state_->builtin.allocate(bytes, a.stream, a.lifetime);
    });
  }
  auto owner = allocate_shared(bytes);
  auto* ptr = owner.get();
  std::lock_guard<std::mutex> lock(state_->mutex);
  if (!state_->raw.try_emplace(ptr, owner).second)
    throw std::logic_error("strategy returned a live address");
  return ptr;
}
void MemoryClient::release(void* ptr) const {
  if (!ptr) return;
  if (state_->builtin.pool) {
    auto bytes = state_->builtin.release(ptr);
    if (!state_->builtin.inline_stats) state_->account->retire(bytes);
    return;
  }
  std::shared_ptr<std::byte> owner;
  {
    std::lock_guard<std::mutex> lock(state_->mutex);
    auto& raw = state_->raw;
    auto it = raw.find(ptr);
    if (it == raw.end())
      throw std::invalid_argument("foreign or released allocation");
    owner = std::move(it->second);
    raw.erase(it);
  }
}
}  // namespace infini::rt

#pragma once

#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#include "memory_policy.h"

namespace infini::rt::detail {

// A device budget is shared by contexts, but pointers never cross contexts.
// This registry lives in libinfinirt. Weak entries do not prolong a model's
// lifetime. Keep a charge through deferred cleanup, past the last pool handle.
template <class Cache>
class ArenaReservation {
  struct Entry {
    std::weak_ptr<Cache> pool;
    MemoryPoolOptions options;
    Cache* pending = nullptr;  // Last owner failed to retire the backing.
  };
  struct Budget {
    std::mutex mutex;
    std::condition_variable changed;
    std::thread::id builder;
    std::size_t reserved = 0, limit = SIZE_MAX;
    std::map<void*, Entry> contexts;
  };

  static std::shared_ptr<Budget> budget_for(Device device) {
    static std::mutex mutex;
    static std::map<std::pair<Device::Type, int>, std::weak_ptr<Budget>>
        devices;
    std::lock_guard<std::mutex> guard(mutex);
    auto& slot = devices[{device.type(), device.index()}];
    auto ptr = slot.lock();
    if (!ptr) slot = ptr = std::make_shared<Budget>();
    return ptr;
  }

  static bool compatible(const MemoryPoolOptions& a,
                         const MemoryPoolOptions& b) {
    return a.capacity_bytes == b.capacity_bytes &&
           (a.capacity_bytes || a.free_percent == b.free_percent) &&
           a.reserve_bytes == b.reserve_bytes &&
           a.small_region_bytes == b.small_region_bytes &&
           (!a.small_region_bytes ||
            a.small_request_limit == b.small_request_limit) &&
           a.reuse == b.reuse;
  }

  std::shared_ptr<Budget> budget_;
  std::size_t bytes_ = 0;
  void* key_ = nullptr;
  bool linear_ = false;

 public:
  std::size_t physical_bytes() const noexcept { return bytes_; }
  bool linear() const noexcept { return linear_; }

  ArenaReservation() = default;
  ArenaReservation(const ArenaReservation&) = delete;
  ~ArenaReservation() {
    if (!bytes_) return;
    std::lock_guard<std::mutex> lock(budget_->mutex);
    budget_->contexts.erase(key_);
    budget_->reserved -= bytes_;
    if (!budget_->reserved) budget_->limit = SIZE_MAX;
  }

  void retain(Cache* state) noexcept {
    if (!bytes_) return;
    std::lock_guard<std::mutex> lock(budget_->mutex);
    budget_->contexts.at(key_).pending = state;
  }

  static std::shared_ptr<Cache> existing(Device d, void* key) {
    auto budget = budget_for(d);
    std::lock_guard<std::mutex> lock(budget->mutex);
    auto it = budget->contexts.find(key);
    if (it == budget->contexts.end()) return {};
    auto pool = it->second.pool.lock();
    if (!pool) throw std::logic_error("arena not available during transition");
    return pool;
  }

  void snapshot(MemoryPoolStats& stats) const {
    if (!budget_) return;
    std::lock_guard<std::mutex> lock(budget_->mutex);
    stats.device_reserved_bytes = budget_->reserved;
    if (budget_->limit != SIZE_MAX) stats.device_budget_bytes = budget_->limit;
  }

  static std::shared_ptr<Cache> acquire(std::unique_ptr<Cache> candidate,
                                        const MemoryPoolOptions& o) {
    auto d = candidate->device_;
    RequirePoolIdentity(d.type(), o.policy);
    if (o.policy != MemoryPoolPolicy::Arena) {
      if (o.device_budget_bytes)
        throw std::invalid_argument("device budgets require Arena");
      candidate->initialize(o, 0);
      return {candidate.release(), Cache::dispose};
    }
    auto ctx = candidate->context;
    if ((candidate->caps.current_context || candidate->caps.stream_context) &&
        (!ctx.valid() || !ctx.context))
      throw std::invalid_argument("cannot verify arena context");
    auto budget = budget_for(d);
    std::unique_lock<std::mutex> lock(budget->mutex);
    const auto me = std::this_thread::get_id();
    if (budget->builder == me)
      throw std::logic_error("recursive arena construction");
    budget->changed.wait(lock,
                         [&] { return budget->builder == std::thread::id{}; });
    auto entry = budget->contexts.find(ctx.context);
    Cache* pending = nullptr;
    if (entry != budget->contexts.end()) {
      if (auto existing = entry->second.pool.lock()) {
        const bool match =
            (compatible(o, MemoryPoolOptions{}) ||
             compatible(entry->second.options, o)) &&
            (!o.alignment_bytes ||
             *o.alignment_bytes == existing->layout.alignment) &&
            (!o.device_budget_bytes || o.device_budget_bytes == budget->limit);
        lock.unlock();
        if (!match)
          throw std::invalid_argument("conflicting shared arena configuration");
        return existing;
      }
      // A queued deleter may still own this address. Never allocate a
      // replacement until its final fence and native free have succeeded.
      pending = entry->second.pending;
      if (!pending) throw std::logic_error("arena retirement in progress");
    }
    budget->builder = me;
    lock.unlock();
    auto finish = [&] {
      budget->builder = {};
      lock.unlock();
      budget->changed.notify_all();
    };
    try {
      if (pending && !Cache::cleanup(pending))
        throw std::runtime_error("previous arena still owns device memory");
      const auto& caps = runtime::MemorySupport(d.type());
      if (!caps.memory_info && d.type() != Device::Type::kCpu &&
          NeedsMemoryInfo(o))
        throw NativeError(caps.unsupported,
                          "Arena requires MemGetInfo or explicit capacity "
                          "without a reserve");
      const auto& layout = candidate->layout;
      auto bytes = ReservationSize(d, o, layout);
      const auto granularity = o.capacity_bytes ? 0 : LinearGranularity(d);
      lock.lock();
      if (o.device_budget_bytes && budget->limit != SIZE_MAX &&
          o.device_budget_bytes != budget->limit)
        throw std::invalid_argument("conflicting device budget");
      const auto limit =
          o.device_budget_bytes ? o.device_budget_bytes : budget->limit;
      if (limit <= budget->reserved) throw std::bad_alloc();
      const auto available = limit - budget->reserved;
      if (!o.capacity_bytes) bytes = std::min(bytes, layout.usable(available));
      auto physical = layout.physical(bytes);
      // Round the physical reservation down after applying both budgets.
      // Keep the exact layout for explicit capacities and small budgets.
      if (granularity) {
        const auto aligned = physical - physical % granularity;
        const auto usable = layout.usable(aligned);
        if (usable > o.small_region_bytes) {
          physical = aligned;
          bytes = usable;
          candidate->reservation.linear_ = true;
        }
      }
      if (!bytes || physical > available) throw std::bad_alloc();
      // Charge before the first SDK allocation. Construction rollback and
      // normal retirement go through the same owner and confirmation path.
      auto& slot = budget->contexts.try_emplace(ctx.context).first->second;
      auto& charge = candidate->reservation;
      charge.budget_ = budget;
      charge.key_ = ctx.context;
      charge.bytes_ = physical;
      budget->reserved += physical;
      lock.unlock();
      std::shared_ptr<Cache> result(candidate.release(), Cache::dispose);
      result->initialize(o, bytes);
      lock.lock();
      // Only a published reservation may set policy for other contexts.
      // The device builder serializes admission while initialize runs.
      budget->limit = limit;
      if (d.type() != Device::Type::kCpu && !o.capacity_bytes &&
          limit == SIZE_MAX)
        budget->limit = budget->reserved;
      slot = {result, o};
      finish();
      return result;
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      finish();
      throw;
    }
  }
};
}  // namespace infini::rt::detail

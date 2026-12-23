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

 public:
  ArenaReservation() = default;
  ArenaReservation(const ArenaReservation&) = delete;
  ~ArenaReservation() {
    if (!bytes_) return;
    std::lock_guard<std::mutex> lock(budget_->mutex);
    budget_->reserved -= bytes_;
    if (!budget_->reserved) budget_->limit = SIZE_MAX;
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
    if (o.policy != MemoryPoolPolicy::Arena) {
      if (o.device_budget_bytes || o.sharing == ArenaSharing::Shared)
        throw std::invalid_argument("device budgets and sharing require Arena");
      candidate->initialize(o, 0);
      return {candidate.release(), Cache::dispose};
    }
    if (o.sharing != ArenaSharing::Private &&
        o.sharing != ArenaSharing::Shared &&
        o.sharing != ArenaSharing::Automatic)
      throw std::invalid_argument("invalid arena sharing mode");
    const bool shared =
        o.sharing == ArenaSharing::Shared ||
        (o.sharing == ArenaSharing::Automatic && !o.capacity_bytes);
    auto ctx = candidate->context;
    if (shared && d.type() != Device::Type::kCpu &&
        (!ctx.valid() || !ctx.context))
      throw std::invalid_argument(
          "shared arena needs a verified context, use an explicit private "
          "capacity");
    auto budget = budget_for(d);
    std::unique_lock<std::mutex> lock(budget->mutex);
    const auto me = std::this_thread::get_id();
    if (budget->builder == me)
      throw std::logic_error("recursive arena construction");
    budget->changed.wait(lock,
                         [&] { return budget->builder == std::thread::id{}; });
    if (o.device_budget_bytes && budget->limit != SIZE_MAX &&
        o.device_budget_bytes != budget->limit)
      throw std::invalid_argument("conflicting device budget");
    if (shared) {
      for (auto it = budget->contexts.begin(); it != budget->contexts.end();)
        if (it->second.pool.expired())
          it = budget->contexts.erase(it);
        else
          ++it;
      auto& entry = budget->contexts[ctx.context];
      if (auto existing = entry.pool.lock()) {
        const bool match =
            compatible(entry.options, o) &&
            (!o.device_budget_bytes || o.device_budget_bytes == budget->limit);
        lock.unlock();
        if (!match)
          throw std::invalid_argument("conflicting shared arena configuration");
        return existing;
      }
    }

    // Serialize budget decisions, never SDK calls under the directory lock.
    const auto limit =
        o.device_budget_bytes ? o.device_budget_bytes : budget->limit;
    if (limit <= budget->reserved) throw std::bad_alloc();
    budget->builder = me;
    lock.unlock();
    auto finish = [&] {
      budget->builder = {};
      lock.unlock();
      budget->changed.notify_all();
    };
    try {
      auto bytes = ReservationSize(d, o);
      lock.lock();
      const auto available = limit - budget->reserved;
      if (!o.capacity_bytes && bytes > available)
        bytes = available - available % 256;
      if (!bytes || bytes > available) throw std::bad_alloc();
      lock.unlock();
      candidate->initialize(o, bytes);
      std::shared_ptr<Cache> result(candidate.release(), Cache::dispose);
      lock.lock();
      auto& charge = result->reservation;
      charge.budget_ = budget;
      charge.bytes_ = bytes;
      budget->reserved += bytes;
      budget->limit = limit;
      // Freeze the unclaimed headroom until these arenas have retired.
      if (d.type() != Device::Type::kCpu && !o.capacity_bytes &&
          limit == SIZE_MAX)
        budget->limit = std::min(budget->limit, budget->reserved);
      if (shared) budget->contexts.at(ctx.context) = {result, o};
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

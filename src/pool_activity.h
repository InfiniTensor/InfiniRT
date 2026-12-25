#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>

// Keep the implementation and its retirement test on the same path.
// Stripes are used only after a shared Arena switches to parallel mode.
#if defined(WITH_ASCEND) || defined(WITH_HYGON)
#define INFINI_RT_STRIPED_ADMISSION 1
#endif

namespace infini::rt::detail {
// Stop admission only for explicit stream retirement. A normal trim can
// overlap every checkout or handoff. Releases never have to wait for a
// caller that might itself be waiting for a completion callback.
class PoolActivity {
 public:
#ifdef INFINI_RT_STRIPED_ADMISSION
  // A parallel Arena already has one cache line per reuse slot. Keep
  // admission traffic on that line instead of bouncing the pool-wide
  // word between workers on every checkout. Slot collisions are allowed.
  struct Stripe {
    std::atomic<std::size_t> calls{0};
  };

#endif
  class Call {
   public:
#ifdef INFINI_RT_STRIPED_ADMISSION
    explicit Call(PoolActivity& pool, Stripe* stripe = nullptr)
        : pool_(pool), previous_(current_), stripe_(stripe) {
#else
    explicit Call(PoolActivity& pool) : pool_(pool), previous_(current_) {
#endif
      for (auto* p = previous_; p; p = p->previous_)
        if (&p->pool_ == &pool)
          throw std::logic_error("recursive pool operation");
#ifdef INFINI_RT_STRIPED_ADMISSION
      // Sequential consistency pairs this increment + gate check with
      // stop's gate close + stripe scan. Either the scan observes us or
      // we see a closed gate before touching any borrowed stream.
      if (stripe_) stripe_->calls.fetch_add(1);
      auto previous = stripe_ ? pool_.state_.load() : pool_.state_.fetch_add(2);
#else
      auto previous = pool_.state_.fetch_add(2);
#endif
      concurrent_ = previous != 0;
      if (previous & 1) {
#ifdef INFINI_RT_STRIPED_ADMISSION
        pool_.leave(stripe_);
#else
        pool_.leave();
#endif
        throw std::logic_error("pool retiring a stream");
      }
      current_ = this;
    }
    bool concurrent() const noexcept { return concurrent_; }
    ~Call() {
      current_ = previous_;
#ifdef INFINI_RT_STRIPED_ADMISSION
      pool_.leave(stripe_);
#else
      pool_.leave();
#endif
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;

   private:
    friend class PoolActivity;
    inline static thread_local Call* current_ = nullptr;
    PoolActivity& pool_;
    Call* previous_;
#ifdef INFINI_RT_STRIPED_ADMISSION
    Stripe* stripe_;
#endif
    bool concurrent_;
  };

  class Stop {
   public:
#ifdef INFINI_RT_STRIPED_ADMISSION
    template <class Idle>
    Stop(PoolActivity& pool, Idle stripes_idle) : pool_(pool) {
      pool.stop(stripes_idle);
    }
#else
    explicit Stop(PoolActivity& pool) : pool_(pool) { pool.stop(); }
#endif
    ~Stop() { pool_.state_.fetch_and(~std::size_t{1}); }
    Stop(const Stop&) = delete;
    Stop& operator=(const Stop&) = delete;

   private:
    PoolActivity& pool_;
  };

 private:
#ifdef INFINI_RT_STRIPED_ADMISSION
  template <class Idle>
  void stop(Idle stripes_idle) {
#else
  void stop() {
#endif
    for (auto* p = Call::current_; p; p = p->previous_)
      if (&p->pool_ == this)
        throw std::logic_error("cannot retire from an active pool call");
    std::unique_lock<std::mutex> lock(mutex_);
    if (state_.fetch_or(1) & 1)
      throw std::logic_error("pool already retiring a stream");
#ifdef INFINI_RT_STRIPED_ADMISSION
    idle_.wait(lock, [&] { return state_.load() == 1 && stripes_idle(); });
#else
    idle_.wait(lock, [&] { return state_.load() == 1; });
#endif
  }

#ifdef INFINI_RT_STRIPED_ADMISSION
  void leave(Stripe* stripe) {
    const bool wake =
        stripe ? stripe->calls.fetch_sub(1) == 1 && (state_.load() & 1)
               : state_.fetch_sub(2) == 3;
    if (wake) {
#else
  void leave() {
    if (state_.fetch_sub(2) == 3) {
#endif
      std::lock_guard<std::mutex> lock(mutex_);
      idle_.notify_one();
    }
  }

  // Low bit closes admission. Unstriped callers contribute two each.
  std::atomic<std::size_t> state_{0};
  std::mutex mutex_;
  std::condition_variable idle_;
};
}  // namespace infini::rt::detail

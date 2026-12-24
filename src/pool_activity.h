#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>

namespace infini::rt::detail {
// Stop admission only for explicit stream retirement. A normal trim can
// overlap every checkout or handoff. Releases never have to wait for a
// caller that might itself be waiting for a completion callback.
class PoolActivity {
 public:
  class Call {
   public:
    explicit Call(PoolActivity& pool) : pool_(pool), previous_(current_) {
      for (auto* p = previous_; p; p = p->previous_)
        if (&p->pool_ == &pool)
          throw std::logic_error("recursive pool operation");
      auto previous = pool_.state_.fetch_add(2);
      concurrent_ = previous != 0;
      if (previous & 1) {
        pool_.leave();
        throw std::logic_error("pool retiring a stream");
      }
      current_ = this;
    }
    bool concurrent() const noexcept { return concurrent_; }
    ~Call() {
      current_ = previous_;
      pool_.leave();
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;

   private:
    friend class PoolActivity;
    inline static thread_local Call* current_ = nullptr;
    PoolActivity& pool_;
    Call* previous_;
    bool concurrent_;
  };

  class Stop {
   public:
    explicit Stop(PoolActivity& pool) : pool_(pool) { pool.stop(); }
    ~Stop() { pool_.state_.fetch_and(~std::size_t{1}); }
    Stop(const Stop&) = delete;
    Stop& operator=(const Stop&) = delete;

   private:
    PoolActivity& pool_;
  };

 private:
  void stop() {
    for (auto* p = Call::current_; p; p = p->previous_)
      if (&p->pool_ == this)
        throw std::logic_error("cannot retire from an active pool call");
    std::unique_lock<std::mutex> lock(mutex_);
    if (state_.fetch_or(1) & 1)
      throw std::logic_error("pool already retiring a stream");
    idle_.wait(lock, [&] { return state_.load() == 1; });
  }

  void leave() {
    if (state_.fetch_sub(2) == 3) {
      std::lock_guard<std::mutex> lock(mutex_);
      idle_.notify_one();
    }
  }

  // Low bit closes admission. Each in-flight caller contributes two.
  std::atomic<std::size_t> state_{0};
  std::mutex mutex_;
  std::condition_variable idle_;
};
}  // namespace infini::rt::detail

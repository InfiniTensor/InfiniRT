#include <infini/rt/device_guard.h>
#include <infini/rt/memory_manager.h>

#include <array>
#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../src/pool_activity.h"
#include "device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
constexpr size_t workers = 6, unit = 4096, capacity = unit * 128;
void check(bool ok) {
  if (!ok) throw std::runtime_error("concurrent Arena invariant");
}
template <class F>
void invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("foreign allocation accepted");
}

#ifdef INFINI_RT_STRIPED_ADMISSION
// Two overlapping workers can hash to the same stripe. Retirement must
// wait for both, reject new checkouts and reopen admission after the stop.
void retirement() {
  using Activity = detail::PoolActivity;
  Activity pool;
  Activity::Stripe stripe;
  std::atomic<unsigned> entered{0}, release{0}, exited{0};
  std::atomic<bool> stopped{false};
  auto worker = [&](unsigned id) {
    {
      Activity::Call call(pool, &stripe);
      ++entered;
      while (release.load() < id) std::this_thread::yield();
    }
    ++exited;
  };
  std::thread a(worker, 1), b(worker, 2);
  while (entered.load() < 2) std::this_thread::yield();
  std::thread retiring([&] {
    Activity::Stop stop(pool, [&] { return stripe.calls.load() == 0; });
    stopped = true;
  });
  for (;;) {
    try {
      Activity::Call probe(pool);
    } catch (const std::logic_error&) {
      break;
    }
    std::this_thread::yield();
  }
  release = 1;
  while (!exited.load()) std::this_thread::yield();
  check(!stopped && stripe.calls.load() == 1);
  try {
    Activity::Call rejected(pool, &stripe);
    check(false);
  } catch (const std::logic_error&) {
  }
  release = 2;
  a.join();
  b.join();
  retiring.join();
  check(stopped && !stripe.calls.load());
  Activity::Call reopened(pool, &stripe);
}
#endif

void run(Device d, const std::array<r::Stream, workers>& streams) {
  MemoryPoolOptions options{MemoryPoolPolicy::Arena, capacity};
  options.alignment_bytes = unit;
  MemoryManager m(d, options), peer(d);
  MultiStreamMemoryPool bare(d, options);
  std::vector<MemoryClient> clients;
  for (size_t i = 0; i < workers; ++i)
    clients.push_back((i % 2 ? peer : m).bind("worker", streams[i]));
  auto common = m.bind("shared", streams[0]);
  std::atomic<unsigned> arrived{0}, held{0};
  std::atomic<bool> release{false};
  std::array<std::byte*, workers> ptrs{};
  std::vector<std::thread> threads;
  for (size_t i = 0; i < workers; ++i) {
    threads.emplace_back([&, i] {
      DeviceGuard guard(d.type(), d.index(), true);
      auto c = clients[i];
      ++arrived;
      while (arrived.load() != workers) std::this_thread::yield();
      for (int j = 0; j < 5000; ++j) {
        auto& owner = (j % 13 == 0) ? common : c;
        auto bytes = unit + (j % 17 == 0 ? 1 : 0);
        auto* p = owner.allocate_raw(bytes);
        check(reinterpret_cast<uintptr_t>(p) % unit == 0);
        if (j % 113 == 0) {
          auto x = owner.allocate_shared(17);
          check(x.get() != p && owner.stats().live_bytes >= bytes + 17);
          invalid([&] { bare.release(p); });
        }
        owner.release(p);
      }
      for (int j = 0; j < 100; ++j) c.release(c.allocate_raw(unit));
      ptrs[i] = c.allocate_raw(unit);
      ++held;
      while (!release.load()) std::this_thread::yield();
      // Ownership is client-bound, not thread-bound.
      auto k = (i + 1) % workers;
      clients[k].release(ptrs[k]);
    });
  }
  while (arrived.load() != workers) std::this_thread::yield();
  for (int j = 0; j < 64; ++j) {
    auto view = peer.stats();
    check(view.active_bytes <= capacity &&
          view.peak_bytes >= view.active_bytes &&
          view.free_bytes <= capacity - view.active_bytes);
    if (j % 16 == 0) m.trim();
    std::this_thread::yield();
  }
  while (held.load() != workers) std::this_thread::yield();
  for (size_t i = 0; i < workers; ++i) {
    for (size_t j = 0; j < i; ++j) check(ptrs[i] != ptrs[j]);
    check(clients[i].stats().live_allocations == 1);
    invalid([&] { clients[(i + 1) % workers].release(ptrs[i]); });
  }
  auto snapshot = m.stats();
  check(snapshot.active_allocations == workers &&
        snapshot.active_bytes == workers * unit &&
        snapshot.requested_bytes == workers * unit &&
        snapshot.peak_bytes >= workers * unit);
  release = true;
  for (auto& t : threads) t.join();
  check(!common.stats().live_bytes);
  for (auto& c : clients) check(!c.stats().live_allocations);
  // A full-capacity request must evict every idle stripe, even without trim.
  auto* all = clients[0].allocate_raw(capacity);
  check(m.stats().peak_bytes == capacity);
  clients[0].release(all);
  invalid([&] { clients[0].release(all); });
  auto* left = clients[0].allocate_raw(unit);
  auto* middle = clients[1].allocate_raw(unit);
  auto* right = clients[2].allocate_raw(unit);
  clients[0].release(left);
  clients[2].release(right);
  clients[1].release(middle);
  check(m.stats().largest_free == capacity &&
        m.stats().active_allocations == 0);
  for (auto s : streams) m.retire_stream(s);
}
}  // namespace
int main() {
#ifdef INFINI_RT_STRIPED_ADMISSION
  retirement();
#endif
  Device d(r::generated_detail::kDefaultDeviceType);
  if (int rc = test::ProbeDevices(d.type())) return rc;
  DeviceGuard guard(d.type(), d.index(), true);
  std::array<r::Stream, workers> streams{};
  for (auto& s : streams) check(r::StreamCreate(&s) == r::kSuccess);
  run(d, streams);
  for (auto s : streams) check(r::StreamDestroy(s) == r::kSuccess);
}

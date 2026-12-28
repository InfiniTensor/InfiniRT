#include <infini/rt/worker_affinity.h>

#include <chrono>

#include "test_helper.h"

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <future>
#include <thread>

namespace {

using infini::rt::AffinityWorker;
using infini::rt::WorkerAffinity;
using infini::rt::test::TestContext;
using State = WorkerAffinity::State;
using Policy = WorkerAffinity::Policy;
using namespace std::chrono_literals;

class IdleThread {
 public:
  IdleThread()
      : thread_([this] {
          started_.set_value(static_cast<int>(syscall(SYS_gettid)));
          stop_.get_future().wait();
        }) {
    tid = started_.get_future().get();
  }

  ~IdleThread() {
    stop_.set_value();
    thread_.join();
  }

  int tid;

 private:
  std::promise<int> started_;
  std::promise<void> stop_;
  std::thread thread_;
};

cpu_set_t Mask(int tid) {
  cpu_set_t mask{};
  if (sched_getaffinity(tid, sizeof(mask), &mask) != 0) CPU_ZERO(&mask);
  return mask;
}

bool Same(const cpu_set_t& a, const cpu_set_t& b) { return CPU_EQUAL(&a, &b); }

void Run(TestContext& test, int first, int second, const cpu_set_t& original) {
  const std::vector<int> nodes{-1, -1};
  const std::vector<AffinityWorker> group{{first, 1}, {second, 0}};
  const int self = static_cast<int>(syscall(SYS_gettid));
  for (const auto& invalid :
       std::vector<std::vector<AffinityWorker>>{{},
                                                {{self, 0}},
                                                {{first, 2}},
                                                {{-1, 1}},
                                                {{first, 0}, {first, 1}},
                                                {{first, 0}, {second, 0}}}) {
    WorkerAffinity scope(invalid, nodes, "invalid", 8);
    test.Expect(scope.state() == State::kUnavailable,
                "Invalid worker accepted.");
  }

  for (int n = 0; n < 8; ++n) {
    WorkerAffinity scope(group, nodes, "short", n);
    test.Expect(scope.state() == State::kUnavailable,
                "Insufficient budget triggered a search.");
  }

  cpu_set_t bound{};
  {
    WorkerAffinity scope(group, nodes, "decode", 8);
    for (bool bind : {false, true, true, false, true, false, false, true}) {
      test.Expect(scope.state() == State::kSampling, "Premature selection.");
      const auto a = Mask(first);
      const auto b = Mask(second);
      if (bind) {
        bound = a;
        cpu_set_t intersection;
        CPU_AND(&intersection, &a, &b);
        test.Expect(CPU_COUNT(&intersection) == 0 && CPU_COUNT(&a) > 0 &&
                        CPU_COUNT(&b) > 0,
                    "Bound workers must have disjoint nonempty masks.");
      } else {
        test.Expect(Same(a, original) && Same(b, original),
                    "Wrong baseline masks.");
      }
      test.Expect(Same(Mask(0), original), "Controller mask changed.");
      scope.Observe(bind ? 90ns : 100ns);
    }
    scope.Observe(-1ns);
    scope.Finish();
    test.Expect(scope.state() == State::kSelected &&
                    scope.policy() == Policy::kPartition &&
                    Same(Mask(first), bound),
                "A settled decision changed.");
  }
  test.Expect(Same(Mask(first), original) && Same(Mask(second), original),
              "Destruction did not restore both workers.");
  {
    WorkerAffinity cached(group, nodes, "decode", 0);
    test.Expect(cached.state() == State::kCached && Same(Mask(first), bound),
                "A cache hit should not require warmup.");
    test.Expect(cached.Restore() && Same(Mask(first), original),
                "Explicit restore failed.");
  }
  {
    WorkerAffinity reversed({{first, 0}, {second, 1}}, nodes, "decode", 0);
    WorkerAffinity changed(group, nodes, "prefill", 0);
    WorkerAffinity different(group, {0, 0}, "decode", 0);
    test.Expect(reversed.state() == State::kUnavailable &&
                    changed.state() == State::kUnavailable &&
                    different.state() == State::kUnavailable,
                "A decision leaked into a different workload or topology.");
  }
  int case_id = 0;
  for (const auto& times :
       std::vector<std::array<int, 8>>{{100, 96, 90, 100, 229, 210, 100, 96},
                                       {100, 101, 101, 100, 101, 100, 100, 101},
                                       {100, 90, 99, 100, 99, 100, 100, 101},
                                       {100, 90, 100, 90, 100, 90, 100, 90}}) {
    WorkerAffinity scope(group, nodes, "noise" + std::to_string(case_id++), 8);
    for (int ns : times) scope.Observe(std::chrono::nanoseconds(ns));
    test.Expect(scope.state() == State::kSelected &&
                    scope.policy() == Policy::kInherit &&
                    Same(Mask(first), original),
                "Noise or slowdown selected a partition.");
  }
  {
    WorkerAffinity scope(group, nodes, "cancel", 8);
    scope.Observe(100ns);
    scope.Observe(0ns);
    test.Expect(
        scope.state() == State::kUnavailable && Same(Mask(first), original),
        "Invalid sample did not cancel a trial.");
    WorkerAffinity retry(group, nodes, "cancel", 8);
    test.Expect(retry.state() == State::kSampling, "Cached an aborted trial.");
    retry.Observe(100ns);
    retry.Finish();
    test.Expect(Same(Mask(first), original), "Early finish leaked a mask.");
  }
  {
    WorkerAffinity scope(group, nodes, "rollback", 8);
    test.Expect(sched_setaffinity(second, sizeof(bound), &bound) == 0,
                "Cannot emulate an external scheduler.");
    scope.Observe(100ns);
    test.Expect(scope.state() == State::kUnavailable &&
                    Same(Mask(first), original) && Same(Mask(second), bound),
                "Partial transition did not roll back safely.");
    WorkerAffinity prebound(group, nodes, "decode", 8);
    test.Expect(prebound.state() == State::kUnavailable,
                "A prebound worker should be left alone.");
    test.Expect(sched_setaffinity(second, sizeof(original), &original) == 0,
                "Cannot reset test worker.");
  }
  {
    WorkerAffinity scope(group, nodes, "external", 8);
    scope.Observe(100ns);
    test.Expect(sched_setaffinity(second, sizeof(bound), &bound) == 0,
                "Cannot emulate an external scheduler.");
    test.Expect(!scope.Restore() && scope.state() == State::kRestoreFailed &&
                    scope.policy() == Policy::kUnknown &&
                    Same(Mask(first), original) && Same(Mask(second), bound),
                "External change was silently overwritten.");
    test.Expect(sched_setaffinity(second, sizeof(original), &original) == 0 &&
                    scope.Restore(),
                "Restore retry failed.");
  }
}

}  // namespace
#endif

int main() {
  infini::rt::test::TestContext test;
#if defined(__linux__)
  IdleThread first;
  IdleThread second;
  const auto original = Mask(0);
  {
    WorkerAffinity probe({{first.tid, 0}, {second.tid, 1}}, {-1, -1}, "probe",
                         8);
    if (probe.state() == State::kUnavailable) return 77;
    probe.Observe(100ns);
    if (probe.state() == State::kUnavailable) return 77;
  }
  Run(test, first.tid, second.tid, original);
#else
  infini::rt::WorkerAffinity scope({}, {}, "unsupported", 8);
  test.Expect(scope.state() == infini::rt::WorkerAffinity::State::kUnavailable,
              "Affinity requires a supported host.");
#endif
  return test.ExitCode();
}

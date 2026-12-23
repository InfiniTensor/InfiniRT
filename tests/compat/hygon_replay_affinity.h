#pragma once

#include <cstdio>
#include <cstdlib>

#ifdef __linux__
#include <dirent.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cstring>
#include <vector>
#endif

// DTK helper threads may reset the affinity inherited from taskset. Only
// constrain this standalone benchmark, outside the measured interval.
class ReplayAffinity {
 public:
  ReplayAffinity() {
    const char* spec = std::getenv("REPLAY_AUX_CPUS");
    if (!spec) return;
#ifdef __linux__
    main_ = sched_getcpu();
    if (main_ < 0 || main_ >= CPU_SETSIZE) Fail("invalid main CPU");
    Check(getpid(), main_);
    const auto end = spec + std::strlen(spec);
    for (auto p = spec;;) {
      int cpu = -1;
      const auto parsed = std::from_chars(p, end, cpu);
      if (parsed.ec != std::errc{} || cpu < 0 || cpu >= CPU_SETSIZE ||
          cpu == main_ ||
          std::find(cpus_.begin(), cpus_.end(), cpu) != cpus_.end())
        Fail("expected distinct helper CPUs, separate from the main CPU");
      cpus_.push_back(cpu);
      if (parsed.ptr == end) break;
      if (*parsed.ptr != ',') Fail("expected comma-separated CPU numbers");
      p = parsed.ptr + 1;
    }
    helpers_ = Helpers();
    if (helpers_.size() != cpus_.size()) {
      std::fprintf(stderr, "found %zu helpers, requested %zu CPUs\n",
                   helpers_.size(), cpus_.size());
      Fail("specify one CPU per helper");
    }
    for (size_t i = 0; i < helpers_.size(); ++i) {
      cpu_set_t mask;
      CPU_ZERO(&mask);
      CPU_SET(cpus_[i], &mask);
      if (sched_setaffinity(helpers_[i], sizeof(mask), &mask) != 0) {
        std::perror("sched_setaffinity");
        Fail("cannot bind helper");
      }
    }
    Verify();
    std::printf("AFFINITY main=%d aux=%s\n", main_, spec);
#else
    Fail("requires Linux");
#endif
  }

  void Verify() const {
#ifdef __linux__
    if (cpus_.empty()) return;
    Check(getpid(), main_);
    if (helpers_ != Helpers()) Fail("helper threads changed");
    for (size_t i = 0; i < helpers_.size(); ++i) Check(helpers_[i], cpus_[i]);
#endif
  }

 private:
  [[noreturn]] static void Fail(const char* message) {
    std::fprintf(stderr, "REPLAY_AUX_CPUS: %s\n", message);
    std::exit(5);
  }

#ifdef __linux__
  static std::vector<pid_t> Helpers() {
    DIR* dir = opendir("/proc/self/task");
    if (!dir) Fail("cannot enumerate threads");
    std::vector<pid_t> tids;
    while (auto* entry = readdir(dir)) {
      const auto tid = std::atoi(entry->d_name);
      if (tid > 0 && tid != getpid()) tids.push_back(tid);
    }
    closedir(dir);
    std::sort(tids.begin(), tids.end());
    return tids;
  }

  static void Check(pid_t tid, int cpu) {
    cpu_set_t mask;
    if (sched_getaffinity(tid, sizeof(mask), &mask) != 0 ||
        CPU_COUNT(&mask) != 1 || !CPU_ISSET(cpu, &mask))
      Fail(
          "expected a single fixed CPU per thread, start with taskset -c CORE");
  }

  int main_ = -1;
  std::vector<int> cpus_;
  std::vector<pid_t> helpers_;
#endif
};

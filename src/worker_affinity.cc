#include <infini/rt/worker_affinity.h>

#include "automatic_affinity.h"

#if defined(__linux__)
#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <utility>
#endif

namespace infini::rt {

#if defined(__linux__)
namespace {

using Policy = WorkerAffinity::Policy;
using Samples = std::array<double, WorkerAffinity::kSamples>;
using Cores = std::map<int, std::vector<int>>;
using Key = std::tuple<int, std::string, std::vector<int>,
                       std::vector<std::size_t>, Cores, std::vector<int>>;

struct Decisions {
  std::mutex mutex;
  std::map<Key, Policy> entries;
};

Decisions& Cache() {
  static Decisions cache;
  return cache;
}

// Balance the order of four adjacent pairs and avoid consistently favoring
// the second arm. A single outlier must not select a binding.
constexpr bool kPartition[] = {false, true,  true,  false,
                               true,  false, false, true};

bool PreferPartition(const Samples& samples) {
  static_assert(std::size(kPartition) == WorkerAffinity::kSamples);
  double by_order[2] = {};
  double total_base = 0;
  double total_bound = 0;
  int wins = 0;
  std::array<double, WorkerAffinity::kSamples / 2> gains;
  for (std::size_t i = 0; i < samples.size(); i += 2) {
    const int first = kPartition[i];
    const double base = samples[i + first];
    const double bound = samples[i + 1 - first];
    total_base += base;
    total_bound += bound;
    const double gain = (base - bound) / base;
    gains[i / 2] = gain;
    wins += gain >= 0.01;
    by_order[first] += std::clamp(gain, -0.1, 0.1);
  }
  std::sort(gains.begin(), gains.end());
  return total_bound < total_base && gains[1] + gains[2] >= 0.04 && wins >= 3 &&
         by_order[0] > 0 && by_order[1] > 0 &&
         by_order[0] + by_order[1] >= 0.08;
}

int Node(const std::string& path) {
  DIR* dir = opendir(path.c_str());
  if (!dir) return -1;
  int node = -1;
  while (auto* item = readdir(dir)) {
    int value;
    char extra;
    if (std::sscanf(item->d_name, "node%d%c", &value, &extra) == 1) {
      node = value;
      break;
    }
  }
  closedir(dir);
  return node;
}

// libc may report only the CPUs already allowed for this thread. Compare
// CPU identities with the kernel's online list before narrowing any mask.
bool Unrestricted(const cpu_set_t& mask, const std::string& root) {
  std::ifstream input(root + "/online");
  std::string line;
  if (!std::getline(input, line) || line.empty() || input.peek() != EOF)
    return false;
  cpu_set_t online{};
  const char* cursor = line.data();
  const auto* end = cursor + line.size();
  auto read = [&](unsigned& cpu) {
    const auto result = std::from_chars(cursor, end, cpu);
    cursor = result.ptr;
    return result.ec == std::errc{} && cpu < CPU_SETSIZE;
  };
  for (;;) {
    unsigned first, last;
    if (!read(first)) return false;
    last = first;
    if (cursor != end && *cursor == '-') {
      ++cursor;
      if (!read(last) || last < first) return false;
    }
    for (auto i = first; i <= last; ++i) CPU_SET(i, &online);
    if (cursor == end) return CPU_EQUAL(&mask, &online);
    if (*cursor++ != ',') return false;
  }
}

Cores PhysicalCores(const std::vector<int>& cpus,
                    const std::string& root = "/sys/devices/system/cpu") {
  Cores cores;
  std::set<std::string> seen;
  for (int cpu : cpus) {
    const auto path = root + "/cpu" + std::to_string(cpu);
    std::string siblings;
    if (!(std::ifstream(path + "/topology/thread_siblings_list") >> siblings))
      return {};
    if (!seen.insert(siblings).second) continue;
    const int node = Node(path);
    if (node < 0) return {};
    cores[node].push_back(cpu);
  }
  return cores;
}

// Allocate slots for the entire host, not just the current visible subset.
std::vector<cpu_set_t> Partition(const Cores& cores,
                                 const std::vector<int>& nodes) {
  if (cores.empty()) return {};
  std::map<int, std::size_t> remaining, demand;
  for (int node : nodes) ++demand[node];
  std::map<int, std::vector<std::size_t>> groups;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    int best = cores.begin()->first;
    for (const auto& [node, cpus] : cores) {
      // Break capacity ties in favor of an unserved local device.
      const auto score = cpus.size() * (remaining[best] + 1);
      const auto current = cores.at(best).size() * (remaining[node] + 1);
      if (score > current ||
          (score == current && demand[node] > remaining[node] &&
           demand[best] <= remaining[best]))
        best = node;
    }
    if (++remaining[best] > cores.at(best).size()) return {};
  }
  std::vector<std::size_t> pending;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const int node = nodes[i];
    if (remaining[node]) {
      groups[node].push_back(i);
      --remaining[node];
    } else {
      pending.push_back(i);
    }
  }
  auto next = pending.begin();
  for (auto [node, count] : remaining) {
    for (std::size_t i = 0; i < count; ++i) groups[node].push_back(*next++);
  }
  std::vector<cpu_set_t> masks(nodes.size());
  for (const auto& [node, slots] : groups) {
    const auto& cpus = cores.at(node);
    for (std::size_t i = 0; i < slots.size(); ++i) {
      auto& mask = masks[slots[i]];
      CPU_ZERO(&mask);
      for (auto j = i * cpus.size() / slots.size();
           j < (i + 1) * cpus.size() / slots.size(); ++j)
        CPU_SET(cpus[j], &mask);
    }
  }
  return masks;
}

bool Matches(int tid, const cpu_set_t& mask) noexcept {
  cpu_set_t actual;
  return sched_getaffinity(tid, sizeof(actual), &actual) == 0 &&
         CPU_EQUAL(&actual, &mask);
}

// Resolve the selected PCI function through the SDK, then include hidden
// peers in the same PCI vendor/class so separate jobs agree on slot numbers.
bool Plan(int device, detail::PciBusQuery query, const std::string& inventory,
          const std::string& cpu_root, const cpu_set_t& original,
          cpu_set_t& target) {
  char id[32]{};
  if (!query(device, id, sizeof(id))) return false;
  unsigned domain, bus, dev, fn;
  char extra;
  if (std::sscanf(id, "%8x:%2x:%2x.%1x%c", &domain, &bus, &dev, &fn, &extra) !=
          4 ||
      domain > 0xffff || dev > 31 || fn > 7)
    return false;
  std::snprintf(id, sizeof(id), "%04x:%02x:%02x.%x", domain, bus, dev, fn);
  const auto kind = [&](const std::string& path) {
    std::string vendor, code;
    if (!(std::ifstream(path + "/vendor") >> vendor) ||
        !(std::ifstream(path + "/class") >> code))
      return std::string{};
    return vendor + "/" + code;
  };
  const auto selected = kind(inventory + "/" + id);
  if (selected.empty()) return false;
  std::unique_ptr<DIR, int (*)(DIR*)> dir(opendir(inventory.c_str()), closedir);
  if (!dir) return false;
  std::map<std::string, int> devices;
  while (auto* entry = readdir(dir.get())) {
    if (entry->d_name[0] == '.') continue;
    const auto path = inventory + "/" + entry->d_name;
    if (kind(path) != selected) continue;
    int node = -1;
    if (!(std::ifstream(path + "/numa_node") >> node)) node = -1;
    devices.emplace(entry->d_name, node);
  }
  const auto current = devices.find(id);
  if (current == devices.end()) return false;
  std::vector<int> slots, cpus;
  for (const auto& slot : devices) slots.push_back(slot.second);
  for (int i = 0; i < CPU_SETSIZE; ++i)
    if (CPU_ISSET(i, &original)) cpus.push_back(i);
  const auto masks = Partition(PhysicalCores(cpus, cpu_root), slots);
  if (masks.empty()) return false;
  target = masks[std::distance(devices.begin(), current)];
  return true;
}

struct Placement {
  static constexpr int kNew = -1;
  static constexpr int kInherit = -2;
  int device = kNew;
  cpu_set_t original{};
  cpu_set_t target{};

  void Select(int index, detail::PciBusQuery query, const char* inventory,
              const char* cpu_root) {
    if (device != kNew) {
      // A thread serving multiple devices should not bounce between nodes.
      device = kInherit;
      if (Matches(0, target)) sched_setaffinity(0, sizeof(original), &original);
      return;
    }
    device = kInherit;
    const char* policy = std::getenv("INFINIRT_CPU_AFFINITY");
    if (!policy || std::strcmp(policy, "auto") != 0) return;
    if (sched_getaffinity(0, sizeof(original), &original) ||
        !Unrestricted(original, cpu_root) ||
        !Plan(index, query, inventory, cpu_root, original, target) ||
        !Matches(0, original) || sched_setaffinity(0, sizeof(target), &target))
      return;
    if (Matches(0, target)) {
      device = index;
    } else {
      sched_setaffinity(0, sizeof(original), &original);
    }
  }
};

}  // namespace

void detail::OnDeviceSelected(int device, PciBusQuery query,
                              const char* inventory,
                              const char* cpu_root) noexcept {
  static thread_local Placement placement;
  if (placement.device == device || placement.device == Placement::kInherit)
    return;
  const int saved = errno;
  try {
    placement.Select(device, query, inventory, cpu_root);
  } catch (...) {
    // Placement is optional even when topology discovery runs out of memory.
  }
  errno = saved;
}

struct WorkerAffinity::Impl {
  struct Worker {
    int tid;
    cpu_set_t mask;
    bool bound = false;
  };

  const int owner = getpid();
  Key key;
  std::vector<Worker> workers;
  cpu_set_t original{};
  Samples samples{};
  std::size_t count = 0;

  bool Prepare(const std::vector<AffinityWorker>& group,
               const std::vector<int>& nodes, const std::string& workload) {
    if (workload.empty() || group.empty() || nodes.empty() ||
        sched_getaffinity(0, sizeof(original), &original) != 0)
      return false;
    std::vector<int> cpus;
    for (int i = 0; i < CPU_SETSIZE; ++i)
      if (CPU_ISSET(i, &original)) cpus.push_back(i);
    if (cpus.size() < nodes.size()) return false;
    const auto controller = syscall(SYS_gettid);
    std::vector<std::size_t> slots;
    std::set<int> tids;
    for (auto [tid, slot] : group) {
      if (tid <= 0 || tid == controller || !tids.insert(tid).second ||
          slot >= nodes.size() ||
          std::find(slots.begin(), slots.end(), slot) != slots.end() ||
          access(("/proc/self/task/" + std::to_string(tid)).c_str(), F_OK) ||
          !Matches(tid, original))
        return false;
      slots.push_back(slot);
    }
    auto cores = PhysicalCores(cpus);
    auto plan = Partition(cores, nodes);
    if (plan.empty()) return false;
    for (auto [tid, slot] : group) workers.push_back({tid, plan[slot]});
    key = {owner,          workload, nodes, std::move(slots), std::move(cores),
           std::move(cpus)};
    return true;
  }

  bool Restore() noexcept {
    if (getpid() != owner) return false;
    bool ok = true;
    for (auto& w : workers) {
      if (!w.bound) continue;
      // Do not undo a scheduler change that we did not make.
      if (Matches(w.tid, original) ||
          (Matches(w.tid, w.mask) &&
           sched_setaffinity(w.tid, sizeof(original), &original) == 0 &&
           Matches(w.tid, original))) {
        w.bound = false;
      } else {
        ok = false;
      }
    }
    return ok;
  }

  bool Apply(bool bind) noexcept {
    if (getpid() != owner) return false;
    for (auto& w : workers) {
      if (!Matches(w.tid, w.bound ? w.mask : original)) return false;
      if (w.bound == bind) continue;
      const auto& target = bind ? w.mask : original;
      if (sched_setaffinity(w.tid, sizeof(target), &target) != 0) return false;
      if (bind) w.bound = true;
      if (!Matches(w.tid, target)) {
        if (bind &&
            sched_setaffinity(w.tid, sizeof(original), &original) == 0 &&
            Matches(w.tid, original))
          w.bound = false;
        return false;
      }
      w.bound = bind;
    }
    return true;
  }

  ~Impl() { Restore(); }
};

WorkerAffinity::WorkerAffinity(const std::vector<AffinityWorker>& workers,
                               const std::vector<int>& slot_nodes,
                               const std::string& workload,
                               std::size_t warmup_budget)
    : impl_(std::make_unique<Impl>()) {
  auto& cache = Cache();
  if (warmup_budget < kSamples) {
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.entries.empty()) return;
  }
  if (!impl_->Prepare(workers, slot_nodes, workload)) return;
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto it = cache.entries.find(impl_->key);
    if (it == cache.entries.end()) {
      if (warmup_budget >= kSamples) state_ = State::kSampling;
      return;
    }
    policy_ = it->second;
  }
  if (impl_->Apply(policy_ == Policy::kPartition)) {
    state_ = State::kCached;
  } else {
    Restore();
  }
}

void WorkerAffinity::Observe(std::chrono::nanoseconds elapsed) {
  if (state_ != State::kSampling) return;
  auto& session = *impl_;
  if (elapsed.count() <= 0) {
    Finish();
    return;
  }
  session.samples[session.count++] = static_cast<double>(elapsed.count());
  const bool done = session.count == kSamples;
  const bool bind =
      done ? PreferPartition(session.samples) : kPartition[session.count];
  if (!session.Apply(bind)) {
    Finish();
    return;
  }
  policy_ = bind ? Policy::kPartition : Policy::kInherit;
  if (done) {
    state_ = State::kSelected;
    auto& cache = Cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.entries.count(session.key)) return;
    if (cache.entries.size() >= 128) cache.entries.erase(cache.entries.begin());
    cache.entries.emplace(std::move(session.key), policy_);
  }
}

void WorkerAffinity::Finish() noexcept {
  if (state_ == State::kSampling) Restore();
}

bool WorkerAffinity::Restore() noexcept {
  const bool ok = impl_->Restore();
  state_ = ok ? State::kUnavailable : State::kRestoreFailed;
  policy_ = ok ? Policy::kInherit : Policy::kUnknown;
  return ok;
}

#else

struct WorkerAffinity::Impl {};

WorkerAffinity::WorkerAffinity(const std::vector<AffinityWorker>&,
                               const std::vector<int>&, const std::string&,
                               std::size_t) {}

void WorkerAffinity::Observe(std::chrono::nanoseconds) {}

void WorkerAffinity::Finish() noexcept {}

bool WorkerAffinity::Restore() noexcept { return true; }

#endif

WorkerAffinity::~WorkerAffinity() = default;

}  // namespace infini::rt

#include <infini/rt/multistream_memory_pool.h>

#include <atomic>
#include <charconv>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>

#include "capture_scope.h"
#include "extension_capabilities.h"
#include "memory_policy.h"
#include "native_memory.h"
#include "reclamation.h"

namespace infini::rt::detail {
std::size_t ConfiguredBytes(const char* name) {
  const auto* value = std::getenv(name);
  if (!value) return 0;
  const auto* end = value + std::char_traits<char>::length(value);
  std::size_t bytes = 0;
  const auto parsed = std::from_chars(value, end, bytes);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !bytes)
    throw std::invalid_argument(std::string("invalid ") + name);
  return bytes;
}

namespace {
struct MemoryConfiguration {
  MemoryPoolOptions options;
  bool explicit_policy = false;
};

const MemoryConfiguration& configuration() {
  static const auto config = [] {
    MemoryConfiguration result;
    auto& o = result.options;
    if (auto* value = std::getenv("INFINIRT_MEMORY_POLICY")) {
      result.explicit_policy = true;
      const std::string_view name(value);
      if (name == "direct")
        o.policy = MemoryPoolPolicy::Direct;
      else if (name == "on_demand")
        o.policy = MemoryPoolPolicy::OnDemand;
      else if (name != "arena")
        throw std::invalid_argument("invalid INFINIRT_MEMORY_POLICY");
    }
    if (o.policy == MemoryPoolPolicy::Arena)
      o.capacity_bytes = ConfiguredBytes("INFINIRT_ARENA_BYTES");
    return result;
  }();
  return config;
}
}  // namespace

const MemoryPoolOptions& ConfiguredMemoryOptions() {
  return configuration().options;
}

const MemoryPoolOptions& DefaultMemoryOptions(Device::Type type) {
  if (type == Device::Type::kCpu) return ConfiguredMemoryOptions();
  if (type != runtime::generated_detail::kDefaultDeviceType)
    throw std::invalid_argument("unavailable allocation backend");
  // Only the accelerator contract is cached, never a device ordinal,
  // context, available byte count or per-device async capability.
  static const auto options = [type] {
    const auto& config = configuration();
    return ResolveMemoryOptions(config.options, config.explicit_policy,
                                runtime::MemorySupport(type));
  }();
  return options;
}

// Raw pointers have no user-facing pool handle. Keep one client per native
// context between calls, including across the last Free. The shared Arena
// registry serializes actual reservation with stream pool clients.
struct RuntimeMemory {
  using Stream = runtime::Stream;
  using Error = runtime::Error;
  using Key = std::tuple<Device::Type, int, void*>;
  inline static std::atomic<bool> stopped{false};
  struct Registry {
    ~Registry() { stopped = true; }
    std::mutex mutex;
    std::map<Key, std::shared_ptr<RuntimeMemory>> clients;
  };
  static Registry& registry() {
    // Initialize after device selection so pooled resources retire before
    // SDK static teardown. Late callers must never touch a destroyed map.
    if (stopped) throw std::logic_error("runtime allocator shut down");
    static Registry index;
    return index;
  }
  MultiStreamMemoryPool pool;
  runtime::GraphContext context;
  std::mutex mutex;
  std::unordered_map<void*, bool> live;  // true while returning the slice
  explicit RuntimeMemory(Device d) : pool(d) {}

  static Device current() {
    int index = -1;
    Check(runtime::GetDevice(&index), "get allocation device");
    return {runtime_device_type(), index};
  }
  static Key key(Device d, bool may_bind = false,
                 runtime::GraphContext* owner = nullptr) {
    const auto ctx = runtime::AllocationContext(d);
    // A first allocation may still need to bind the calling thread.
    if (!may_bind && ctx.native_status)
      Check(static_cast<Error>(ctx.native_status), "get allocation context");
    if (owner) *owner = ctx;
    return {d.type(), d.index(), ctx.context};
  }

  static std::shared_ptr<RuntimeMemory> client(bool create) {
    const auto device = current();
    auto& index = registry();
    bool lookup;
    {
      std::lock_guard<std::mutex> lock(index.mutex);
      auto it =
          index.clients.lower_bound({device.type(), device.index(), nullptr});
      lookup = it != index.clients.end() &&
               std::get<0>(it->first) == device.type() &&
               std::get<1>(it->first) == device.index();
    }
    if (lookup) {
      const auto id = key(device, create);
      std::lock_guard<std::mutex> lock(index.mutex);
      auto it = index.clients.find(id);
      if (it != index.clients.end()) return it->second;
    }
    if (!create)
      throw std::invalid_argument("no runtime allocations in this context");
    auto candidate = std::make_shared<RuntimeMemory>(device);
    // Some SDKs only bind a context on first stream creation.
    const auto id = key(device, false, &candidate->context);
    if (!candidate->context.valid() ||
        std::get<2>(id) != candidate->pool.context_())
      throw std::runtime_error("allocation context changed");
    std::lock_guard<std::mutex> lock(index.mutex);
    return index.clients.try_emplace(id, candidate).first->second;
  }

  static Error close() {
    const auto device = current();
    auto id = key(device);
    auto& index = registry();
    const auto status =
        MultiStreamMemoryPool::retry_cleanup_(device, std::get<2>(id));
    if (status != runtime::kSuccess) return status;
    std::shared_ptr<RuntimeMemory> retired;
    {
      std::lock_guard<std::mutex> lock(index.mutex);
      auto it = index.clients.find(id);
      if (it == index.clients.end()) return runtime::kSuccess;
      std::lock_guard<std::mutex> owner(it->second->mutex);
      if (it->second.use_count() != 1 || !it->second->live.empty())
        throw std::logic_error("runtime allocations still active");
      retired = std::move(it->second);
      index.clients.erase(it);
    }
    PhysicalPhase phase;
    retired.reset();
    return phase.result().status;
  }

  void* allocate(std::size_t size, const Stream* stream) {
    Stream service = pool.service_stream_();
    if (stream) pool.validate_client_stream_(*stream);
    bool ready = false;
    auto* ptr = pool.borrow_(size, service, std::nullopt, &ready);
    try {
      if (!ready) {
        if (stream)
          pool.order_(*stream, false);
        else
          Check(runtime::StreamSynchronize(service), "make raw memory ready");
      }
      std::lock_guard<std::mutex> lock(mutex);
      live.emplace(ptr, false);
    } catch (...) {
      pool.return_slice_(ptr);
      throw;
    }
    return ptr;
  }

  Error release(void* ptr, const Stream* stream, bool completed = false) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = live.find(ptr);
      if (it == live.end() || it->second)
        throw std::invalid_argument("foreign or retired allocation");
      it->second = true;
    }
    // A synchronous raw pointer can have work on any stream. Async callers
    // must join its users on the specified release stream first.
    Error result = runtime::kSuccess;
    try {
      if (stream) {
        pool.validate_client_stream_(*stream);
        pool.order_(*stream, true);
      } else if (!completed)
        result = runtime::DeviceSynchronize();
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex);
      live.at(ptr) = false;
      throw;
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (result != runtime::kSuccess) {
        live.at(ptr) = false;
        return result;
      }
      live.erase(ptr);
    }
    pool.return_slice_(ptr, !stream);
    return runtime::kSuccess;
  }
};

bool ReleaseCompletedStorage(const runtime::GraphContext& context,
                             void* ptr) noexcept {
  if (RuntimeMemory::stopped || !context.valid() ||
      context.device.type() == Device::Type::kCpu ||
      DefaultMemoryOptions(context.device.type()).policy ==
          MemoryPoolPolicy::Direct)
    return false;
  std::shared_ptr<RuntimeMemory> client;
  {
    auto& index = RuntimeMemory::registry();
    std::lock_guard<std::mutex> lock(index.mutex);
    const auto it = index.clients.find(
        {context.device.type(), context.device.index(), context.context});
    if (it == index.clients.end()) return false;
    client = it->second;
  }
  try {
    return client->release(ptr, nullptr, true) == runtime::kSuccess;
  } catch (...) {
    return false;
  }
}
}  // namespace infini::rt::detail

namespace infini::rt::runtime {
namespace {
template <class F>
Error checked(F f) noexcept {
  try {
    if (detail::managed_capture_active()) return static_cast<Error>(1);
    return f();
  } catch (const detail::NativeError& e) {
    return e.status;
  } catch (const std::bad_alloc&) {
    using Native = generated_detail::DefaultErrorRuntime;
    return static_cast<Error>(Native::kErrorMemoryAllocation);
  } catch (...) {
    return static_cast<Error>(1);
  }
}
bool direct() {
  const auto type = runtime_device_type();
  return type == Device::Type::kCpu ||
         detail::DefaultMemoryOptions(type).policy == MemoryPoolPolicy::Direct;
}
Error allocate(void** ptr, std::size_t n, const Stream* stream) {
  if (!ptr) return static_cast<Error>(1);
  *ptr = nullptr;
  return checked([&] {
    if (direct()) return AllocatePhysical(ptr, n, stream);
    if (n) *ptr = detail::RuntimeMemory::client(true)->allocate(n, stream);
    return kSuccess;
  });
}
Error release(void* ptr, const Stream* stream,
              bool* native_attempted = nullptr) {
  if (!ptr) return kSuccess;
  return checked([&] {
    if (direct()) {
      if (native_attempted) *native_attempted = true;
      return FreePhysical(ptr, stream);
    }
    return detail::RuntimeMemory::client(false)->release(ptr, stream);
  });
}
}  // namespace
Error Malloc(void** ptr, std::size_t n) { return allocate(ptr, n, nullptr); }
Error AllocatePooledStorage(void** ptr, std::size_t n, GraphContext& owner) {
  return checked([&] {
    auto client = detail::RuntimeMemory::client(true);
    owner = client->context;
    *ptr = client->allocate(n, nullptr);
    return kSuccess;
  });
}
Error MallocAsync(void** ptr, std::size_t n, Stream s) {
  return allocate(ptr, n, &s);
}
Error Free(void* ptr) { return release(ptr, nullptr); }
Error ReleaseStorage(void* ptr, bool& native_attempted) noexcept {
  return release(ptr, nullptr, &native_attempted);
}
Error FreeAsync(void* ptr, Stream s) { return release(ptr, &s); }
Error ReleaseMemoryPool() {
  return checked([] {
    // Only this explicit maintenance boundary may retry an orphan's
    // device-wide fence. A queue drain or allocation could be needed
    // to unblock another stream. Retire orphans before checking live users.
    auto status = detail::Reclaimer::retry_storage();
    if (status != kSuccess) return status;
    if (!direct()) return detail::RuntimeMemory::close();
    return kSuccess;
  });
}
}  // namespace infini::rt::runtime

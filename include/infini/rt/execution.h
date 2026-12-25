#pragma once
#include <infini/rt/memory_manager.h>

#include <chrono>
#include <functional>
#include <optional>
#include <stdexcept>

namespace infini::rt {
struct Capabilities {
  bool compiled = false, runtime_available = false, device_available = false;
  bool device_synchronize = false, events = false, memory_info = false;
  bool async_allocation = false, graph = false, graph_task_update = false;
  bool stream_priority = false;
  runtime::Error status = runtime::kSuccess;
};
Capabilities capabilities(Device);
struct AbiInfo {
  unsigned version;
  std::size_t tensor_view_size, tensor_view_alignment, device_size, error_size;
  Device::Type default_backend;
  bool operator==(const AbiInfo& x) const noexcept {
    return version == x.version && tensor_view_size == x.tensor_view_size &&
           tensor_view_alignment == x.tensor_view_alignment &&
           device_size == x.device_size && error_size == x.error_size &&
           default_backend == x.default_backend;
  }
};
inline constexpr AbiInfo header_abi{
    1,
    sizeof(TensorView),
    alignof(TensorView),
    sizeof(Device),
    sizeof(runtime::Error),
    runtime::generated_detail::kDefaultDeviceType};
AbiInfo library_abi() noexcept;

class Completion;
class BoundExecutionContext;
struct ExecutionContext {
  // Bind once per stream lifetime. Copies preserve the generation.
  // Own a client binding, or explicitly borrow an allocator below.
  static BoundExecutionContext on(MemoryClient);
  static ExecutionContext on(Device, runtime::Stream, Allocator* = nullptr);
  void wait(const Completion& producer) const;
  Device device;
  runtime::Stream stream;
  std::uint64_t
      generation;  // changed by the owner on stream/context replacement
  Allocator* allocator = nullptr;
  Storage workspace(std::size_t bytes, std::size_t alignment = 1) const;
  // The raw event handle is backend-specific. Supply its recording device.
  // A host consumer blocks until completion on the producer device.
  void wait(Device source, runtime::Event producer) const;
};

// Keeps the client and its policy alive, without changing the layout or
// cost of the borrowed ExecutionContext. The native stream is still borrowed.
class BoundExecutionContext {
 public:
  Device device() const noexcept { return client_.device(); }
  runtime::Stream stream() const noexcept {
    return client_.allocation_stream();
  }
  ExecutionContext borrow() const& {
    return {device(), stream(), generation_, &client_};
  }
  ExecutionContext borrow() const&& = delete;
  Storage workspace(std::size_t bytes, std::size_t alignment = 1) const {
    return borrow().workspace(bytes, alignment);
  }
  Tensor empty(Layout layout) const { return client_.empty(std::move(layout)); }
  void wait(const Completion& done) const { borrow().wait(done); }
  void wait(Device d, runtime::Event event) const { borrow().wait(d, event); }

 private:
  friend struct ExecutionContext;
  explicit BoundExecutionContext(MemoryClient client)
      : client_(std::move(client)),
        generation_(ExecutionContext::on(device(), stream()).generation) {}
  mutable MemoryClient client_;
  std::uint64_t generation_;
};

inline BoundExecutionContext ExecutionContext::on(MemoryClient client) {
  return BoundExecutionContext(std::move(client));
}

class Resources {
 public:
  Resources() = default;
  Resources(const Resources&) = default;
  // A moved-from batch is empty and may be reused immediately.
  Resources(Resources&&) noexcept;
  Resources& operator=(Resources) noexcept;

  std::size_t retained_bytes() const noexcept { return bytes_; }
  void hold(const Storage&);
  void hold(const Tensor&, Access);
  void hold(std::shared_ptr<void> owner);

 private:
  friend class CompletionQueue;
  friend class CapturedGraph;
  std::vector<std::shared_ptr<void>> owners_;
  struct Binding {
    std::uint64_t id;
    Device device;
    MemoryKind kind;
  };
  std::vector<Binding> bindings_;
  std::size_t bytes_ = 0;
  void swap(Resources&) noexcept;
  void validate(Device) const;
};

// An immutable stream checkpoint. Copies observe the same submission.
// A timeout leaves the checkpoint and its resources intact. An empty handle
// cannot be queried or waited on. Backend failures are reported as exceptions.
class Completion {
 public:
  Completion() noexcept = default;
  bool valid() const noexcept { return static_cast<bool>(state_); }
  bool query() const;
  void wait() const;
  bool wait_for(std::chrono::nanoseconds timeout) const;
  // Drop this reference. A pending owner remains with the queue or graph.
  void release() noexcept { state_.reset(); }

 private:
  friend class CompletionQueue;
  friend class CapturedGraph;
  friend struct ExecutionContext;
  struct State;
  explicit Completion(const ExecutionContext&);
  bool finish(bool block) const;
  std::shared_ptr<State> state_;
};

struct QueueStats {
  std::size_t pending_batches, retained_bytes;
  bool checkpoint_pending;
};

// Cumulative per loaded runtime. Bytes count known storage bindings, not
// opaque external owners or native driver memory. Unknown work is never freed.
enum class CleanupIssue {
  None,
  QueuePending,
  GraphPending,
  CapturePending,
  NativeClose
};
struct ExecutionDiagnostics {
  std::uint64_t quarantined_queues = 0, quarantined_graphs = 0;
  std::uint64_t unconfirmed_captures = 0, native_close_failures = 0;
  std::uint64_t quarantined_bytes = 0;
  CleanupIssue last_issue = CleanupIssue::None;
  Device last_device{};
  std::uint64_t last_generation = 0;
  std::optional<runtime::Error> last_status;
};
ExecutionDiagnostics execution_diagnostics() noexcept;

// One operation at a time. Serialized handoff between threads is allowed.
// The caller keeps the stream and its native context live through drain.
// Reserve retention before attempting submission, including partial failures.
class CompletionQueue {
 public:
  static constexpr std::size_t default_max_batches = 256;
  explicit CompletionQueue(ExecutionContext,
                           std::size_t max_batches = default_max_batches,
                           std::size_t max_bytes = 1ull << 30);
  ~CompletionQueue() noexcept;
  void submit(Resources, const std::function<void()>& work);
  // Record an exact checkpoint after work instead of batching the fence.
  [[nodiscard]] Completion submit_async(Resources,
                                        const std::function<void()>& work);
  QueueStats stats() const;
  void poll();
  void drain();

 private:
  friend class CapturedGraph;
  friend class Tensor;
  const runtime::GraphContext& copy_context() const;
  struct State;
  Completion submit_impl(Resources, const std::function<void()>&, bool);
  State& state() const;
  std::unique_ptr<State> state_;
};

#ifdef INFINI_RT_HAS_GRAPH_API
namespace detail {
struct GraphState;
}
class CapturedGraph {
 public:
  static CapturedGraph capture(ExecutionContext, Resources,
                               const std::function<void()>&);
  void launch(const ExecutionContext&);
  [[nodiscard]] Completion launch_async(const ExecutionContext&);
  // Empty before the first launch. For an untracked launch this records
  // a fence on demand, which may include later work on the same stream.
  Completion last_completion();
  // Transfer ownership to a matching queue without waiting for replay.
  // On success the graph can no longer be launched.
  Completion release_async(CompletionQueue&);
  ~CapturedGraph() noexcept;
  CapturedGraph(const CapturedGraph&) = delete;
  CapturedGraph& operator=(const CapturedGraph&) = delete;

 private:
  using State = detail::GraphState;
  explicit CapturedGraph(std::unique_ptr<State>);
  Completion launch_impl(const ExecutionContext&, bool);
  std::unique_ptr<State> state_;
};
#endif
}  // namespace infini::rt

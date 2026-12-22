#pragma once
#include <infini/rt/tensor.h>

#include <functional>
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

struct ExecutionContext {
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

class Resources {
 public:
  Resources() = default;
  Resources(const Resources&) = default;
  // A moved-from batch is empty and may be reused immediately.
  Resources(Resources&&) noexcept;
  Resources& operator=(Resources) noexcept;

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

// One operation at a time. Serialized handoff between threads is allowed.
// The caller keeps the stream and its native context live through drain.
// Reserve retention before attempting submission, including partial failures.
class CompletionQueue {
 public:
  explicit CompletionQueue(ExecutionContext, std::size_t max_batches = 256,
                           std::size_t max_bytes = 1ull << 30);
  ~CompletionQueue() noexcept;
  void submit(Resources, const std::function<void()>& work);
  void poll();
  void drain();

 private:
  struct State;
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
  ~CapturedGraph() noexcept;
  CapturedGraph(const CapturedGraph&) = delete;
  CapturedGraph& operator=(const CapturedGraph&) = delete;

 private:
  using State = detail::GraphState;
  explicit CapturedGraph(std::unique_ptr<State>);
  std::unique_ptr<State> state_;
};
#endif
}  // namespace infini::rt

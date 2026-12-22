#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>

#include <atomic>
#include <cstdio>

#include "capture_scope.h"
#include "completion_queue.h"
#include "event_ops.h"
#include "explicit_stream.h"
#include "extension_capabilities.h"

namespace infini::rt {
namespace {
using Type = Device::Type;
using detail::Check;
namespace r = runtime;
template <Type... T>
bool enabled(Type type, List<T...>) {
  return ((type == T && DeviceEnabled<T>::value) || ...);
}
void require_eager(bool query, const ExecutionContext& c) {
  if (c.device.type() != Type::kCpu && detail::managed_capture_active())
    throw std::logic_error("queue operation during graph capture");
  if (!query) return;
  r::CaptureState capture;
  Check(r::StreamGetCaptureState(c.stream, &capture), "query queue capture");
  if (capture != r::CaptureState::Detached)
    throw std::logic_error("use graph-owned resources during capture");
}
void validate(const ExecutionContext& c) {
  detail::RequireExplicitStream(c.device, c.stream);
  if (!c.generation) throw std::invalid_argument("nonzero generation required");
}
}  // namespace
AbiInfo library_abi() noexcept { return header_abi; }

Capabilities capabilities(Device device) {
  Capabilities out;
  auto type = device.type();
  out.compiled = enabled(type, AllDeviceTypes{});
  if (!out.compiled) return out;
  int n = 0;
  out.status = r::GetDeviceCount(type, &n);
  out.runtime_available = out.status == r::kSuccess;
  if (!out.runtime_available || device.index() < 0 || device.index() >= n)
    return out;
  DeviceGuard guard(type, device.index());
  if (!guard.active()) {
    out.status = static_cast<r::Error>(1);
    return out;
  }
  out.device_available = true;
  out.device_synchronize = r::IsDeviceSynchronizeSupported();
  out.events = true;
  out.memory_info = type != Type::kKunlun;
#ifdef _WIN32
  if (type == Type::kCpu) out.memory_info = false;
#endif
  const auto features = r::QueryExtensionCapabilities(&out.status);
  out.async_allocation = features.async_allocation;
  out.stream_priority = features.stream_priority;
  out.graph_task_update = features.graph_task_update;
#ifdef INFINI_RT_HAS_GRAPH_API
  out.graph = type != Type::kCpu && type != Type::kKunlun;
#ifdef WITH_ASCEND
  if (type == Type::kAscend)
    out.graph = r::Runtime<Type::kAscend>::SupportsGraphCapture();
#endif
#endif
  return out;
}

Storage ExecutionContext::workspace(std::size_t bytes,
                                    std::size_t alignment) const {
  validate(*this);
  auto s = allocator ? allocator->allocate(device, bytes)
                     : Storage::allocate(device, bytes);
  if (!s.valid() || s.device() != device || s.capacity() < bytes ||
      !aligned(s.data(), alignment) || s.access() != Access::ReadWrite)
    throw std::invalid_argument("workspace contract");
  return s.region(0, bytes);
}
void ExecutionContext::wait(Device source, r::Event producer) const {
  validate(*this);
  if (!producer) throw std::invalid_argument("missing producer event");
  if (source.index() < 0 || !enabled(source.type(), AllDeviceTypes{}) ||
      !enabled(device.type(), AllDeviceTypes{}) ||
      (source.type() == Type::kCpu && source.index() != 0))
    throw std::invalid_argument("invalid event source or consumer");
  if (source.type() == device.type()) {
    // Peer waits within one accelerator backend belong on the consumer.
    DeviceGuard guard(device.type(), device.index(), true);
    Check(r::StreamWaitEvent(stream, producer, 0), "stream dependency");
    return;
  }
  if (source.type() != Type::kCpu && device.type() != Type::kCpu)
    throw std::invalid_argument("incompatible event backend");
  if (detail::managed_capture_active())
    throw std::logic_error("host dependency during graph capture");
  // CPU work is synchronous. Never pass its timestamp to an accelerator.
  DeviceGuard guard(source.type(), source.index(), true);
  Check(r::EventSynchronize(producer), "host dependency");
}

Resources::Resources(Resources&& other) noexcept { swap(other); }

Resources& Resources::operator=(Resources other) noexcept {
  // Finish all potentially throwing copies before replacing any owner.
  swap(other);
  return *this;
}

void Resources::swap(Resources& other) noexcept {
  owners_.swap(other.owners_);
  bindings_.swap(other.bindings_);
  std::swap(bytes_, other.bytes_);
}

void Resources::hold(std::shared_ptr<void> owner) {
  if (!owner.use_count()) throw std::invalid_argument("missing owner");
  owners_.push_back(std::move(owner));
}
void Resources::hold(const Storage& s) {
  if (!s.valid()) throw std::invalid_argument("empty storage owner");
  for (const auto& binding : bindings_)
    if (binding.id == s.id()) return;
  if (s.retained_bytes() > SIZE_MAX - bytes_)
    throw std::length_error("retention byte count");
  bindings_.push_back({s.id(), s.device(), s.kind()});
  try {
    hold(s.retain());
  } catch (...) {
    bindings_.pop_back();
    throw;
  }
  bytes_ += s.retained_bytes();
}
void Resources::hold(const Tensor& t, Access a) {
  t.require(a);
  hold(t.storage());
}
void Resources::validate(Device d) const {
  for (const auto& binding : bindings_)
    if (binding.device != d && binding.kind != MemoryKind::PinnedHost)
      throw std::invalid_argument("storage device mismatch");
}

struct CompletionQueue::State {
  State(ExecutionContext c, std::size_t n, std::size_t b)
      : ctx(c), max_batches(n), max_bytes(b) {}
  ExecutionContext ctx;
  std::size_t max_batches, max_bytes;
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  bool query_capture = false;
  std::size_t count = 0, bytes = 0;
  struct Entry {
    State& state;
    Resources resources;
    Entry(State& s, Resources&& r) : state(s), resources(std::move(r)) {
      ++state.count;
      state.bytes += resources.bytes_;
    }
    ~Entry() {
      --state.count;
      state.bytes -= resources.bytes_;
      // An external deleter can select another device. Restore the queue
      // backend before inspecting or destroying the next event.
      DeviceGuard guard(state.ctx.device.type(), state.ctx.device.index());
      resources.owners_.clear();
    }
  };
  detail::CompletionQueue<r::Stream, r::Event, std::shared_ptr<Entry>,
                          detail::EventOps>
      queue;
  struct Scope {
    State& s;
    explicit Scope(State& x) : s(x) {
      if (s.busy.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent or reentrant queue operation");
    }
    ~Scope() { s.busy.clear(std::memory_order_release); }
  };
};
CompletionQueue::CompletionQueue(ExecutionContext ctx, std::size_t batches,
                                 std::size_t bytes) {
  validate(ctx);
  if (!batches || !bytes || !capabilities(ctx.device).events)
    throw std::invalid_argument("completion queue unavailable");
  DeviceGuard guard(ctx.device.type(), ctx.device.index(), true);
  state_.reset(new State{ctx, batches, bytes});
  state_->query_capture = r::GetExtensionCapabilities().capture_query;
}
void CompletionQueue::submit(Resources incoming,
                             const std::function<void()>& work) {
  auto& s = *state_;
  DeviceGuard guard(s.ctx.device.type(), s.ctx.device.index(), true);
  // Parameters outlive locals. Release even rejected inputs before restoring
  // the caller's device, since a custom deleter can change it.
  Resources pending = std::move(incoming);
  State::Scope scope(s);
  // Release accepted inputs while recursive calls are still excluded.
  Resources resources = std::move(pending);
  resources.validate(s.ctx.device);
  s.queue.check();
  if (s.ctx.device.type() != Type::kCpu) {
    require_eager(s.query_capture, s.ctx);
    // Even work without buffer owners must be fenced by drain().
    auto pressure = [&] {
      return s.count >= s.max_batches || s.bytes >= s.max_bytes ||
             resources.bytes_ > s.max_bytes - s.bytes;
    };
    s.queue.collect(false, pressure());
    if (s.count && pressure()) s.queue.collect(true);
    // No event is sealed until the next poll. The scope excludes nested
    // polling during submission, even if the user callback throws.
    s.queue.retire(s.ctx.stream,
                   std::make_shared<State::Entry>(s, std::move(resources)));
  }
  work();
}
void CompletionQueue::poll() {
  auto& s = *state_;
  State::Scope scope(s);
  DeviceGuard guard(s.ctx.device.type(), s.ctx.device.index(), true);
  require_eager(s.query_capture, s.ctx);
  s.queue.collect(false, true);
}
void CompletionQueue::drain() {
  auto& s = *state_;
  State::Scope scope(s);
  DeviceGuard guard(s.ctx.device.type(), s.ctx.device.index(), true);
  require_eager(s.query_capture, s.ctx);
  s.queue.collect(true);
}
CompletionQueue::~CompletionQueue() noexcept {
  // Poll can leave reusable events. Only a fully drained queue can skip
  // cleanup without selecting the device on the destroying thread.
  if (state_->queue.drained()) return;
  try {
    drain();
  } catch (...) {
    std::fputs("InfiniRT completion unknown, resources quarantined\n", stderr);
    (void)state_.release();
  }
}

#ifdef INFINI_RT_HAS_GRAPH_API
struct detail::GraphState {
  ExecutionContext ctx;
  Resources resources;
  r::GraphContext native = r::CurrentGraphContext(ctx.stream);
  bool check_id = false;
  bool query_capture = false;
  unsigned long long stream_id = 0;
  bool replay_stream_ready() const {
    if (detail::managed_capture_active()) return false;
    if (query_capture) {
      r::CaptureState phase{};
      if (r::StreamGetCaptureState(ctx.stream, &phase) != r::kSuccess ||
          phase != r::CaptureState::Detached)
        return false;
    }
    unsigned long long current = 0;
    if (check_id && (r::StreamGetId(ctx.stream, &current) != r::kSuccess ||
                     current != stream_id))
      return false;
    return !native.valid() ||
           native.matches(r::CurrentGraphContext(ctx.stream));
  }
  r::Graph graph = nullptr;
  r::GraphExec exec = nullptr;
  bool submitted = false, failed = false;
  // While recording, own graphs retired by the callback without allocating
  // in a destructor. On an unconfirmed end the whole chain stays quarantined.
  std::unique_ptr<GraphState> retired;
  static void dispose(std::unique_ptr<GraphState> state) noexcept {
    DeviceGuard guard(state->ctx.device.type(), state->ctx.device.index());
    if (!guard.active() ||
        (state->submitted &&
         (!state->replay_stream_ready() ||
          r::StreamSynchronize(state->ctx.stream) != r::kSuccess))) {
      std::fputs("InfiniRT graph completion unknown, resources quarantined\n",
                 stderr);
      (void)state.release();
      return;
    }
    state.reset();
  }
  void release_retired() noexcept {
    while (retired) {
      auto item = std::move(retired);
      retired = std::move(item->retired);
      dispose(std::move(item));
    }
  }
  ~GraphState() {
    if (exec && r::GraphExecDestroy(exec) != r::kSuccess)
      std::fputs("InfiniRT graph executable destruction failed\n", stderr);
    if (graph && r::GraphDestroy(graph) != r::kSuccess)
      std::fputs("InfiniRT graph destruction failed\n", stderr);
  }
};
CapturedGraph::CapturedGraph(std::unique_ptr<State> s) : state_(std::move(s)) {}
CapturedGraph CapturedGraph::capture(ExecutionContext c, Resources resources,
                                     const std::function<void()>& record) {
  validate(c);
  DeviceGuard guard(c.device.type(), c.device.index(), true);
  Resources inputs = std::move(resources);
  inputs.validate(c.device);
  if (!capabilities(c.device).graph)
    throw std::invalid_argument("graph capture unsupported");
  std::unique_ptr<State> state(new State{c, std::move(inputs)});
  const auto features = r::GetExtensionCapabilities();
  if ((features.current_context || c.device.type() == Type::kNvidia) &&
      !state->native.valid())
    throw std::invalid_argument("unknown or foreign stream context");
  state->query_capture = features.capture_query;
  state->check_id = features.stream_id;
  if (state->check_id)
    Check(r::StreamGetId(c.stream, &state->stream_id),
          "capture stream identity");
  std::exception_ptr error;
  r::CaptureResult end{};
  {
    detail::CaptureScope capture(*state);
    Check(r::StreamBeginCapture(
              c.stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal),
          "begin capture");
    try {
      DeviceGuard callback(c.device.type(), c.device.index(), true);
      record();
    } catch (...) {
      error = std::current_exception();
    }
    end = r::StreamEndCaptureChecked(c.stream);
  }
  state->graph = end.graph;
  if (end.state != r::CaptureState::Detached) {
    (void)state.release();
    throw std::runtime_error(
        "unconfirmed capture end, stream and resources quarantined");
  }
  state->release_retired();
  if (error) std::rethrow_exception(error);
  Check(end.status, "end capture");
  if (!state->graph) throw std::runtime_error("capture returned no graph");
  Check(r::GraphInstantiate(&state->exec, state->graph), "instantiate graph");
  return CapturedGraph(std::move(state));
}
void CapturedGraph::launch(const ExecutionContext& c) {
  auto& s = *state_;
  if (s.failed || c.device != s.ctx.device || c.stream != s.ctx.stream ||
      c.generation != s.ctx.generation)
    throw std::logic_error("stale graph context");
  DeviceGuard guard(c.device.type(), c.device.index(), true);
  if (!s.replay_stream_ready())
    throw std::logic_error("foreign or capturing graph context");
  s.submitted = true;
  s.failed = true;
  Check(r::GraphLaunch(s.exec, c.stream), "launch graph");
  s.failed = false;
}
CapturedGraph::~CapturedGraph() noexcept {
  if (auto* recording = detail::recording_graph) {
    state_->retired = std::move(recording->retired);
    recording->retired = std::move(state_);
    return;
  }
  State::dispose(std::move(state_));
}
#endif
}  // namespace infini::rt

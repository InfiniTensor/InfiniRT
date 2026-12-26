#include <infini/rt/execution.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <optional>
#include <thread>
#include <utility>

#include "capture_scope.h"
#include "completion_queue.h"
#include "completion_state.h"
#include "device_scope.h"
#include "event_ops.h"
#include "explicit_stream.h"
#include "extension_capabilities.h"

namespace infini::rt {
namespace {
using Type = Device::Type;
using detail::Check;
namespace r = runtime;
using Native = r::generated_detail::DefaultErrorRuntime;
template <Type... T>
bool enabled(Type type, List<T...>) {
  return ((type == T && DeviceEnabled<T>::value) || ...);
}
struct BatchMarker : detail::SdkPhase {
  static bool completed(r::Stream stream, bool wait) {
    if (wait) {
      Check(r::StreamSynchronize(stream), "wait for unsealed batch");
      return true;
    }
    if constexpr (!Native::kStreamQueryIsFence) return false;
    // Do not probe allocation or priority support while reclaiming a batch.
    if (runtime_device_type() != Native::kDeviceType ||
        !Native::SupportsStreamQuery())
      return false;
    const auto status = r::QueryForReclamation(stream);
    if (r::IsEventNotReady(status)) return false;
    Check(status, "query unsealed batch");
    return true;
  }
};

void require_eager(bool query, const ExecutionContext& c) {
  if (detail::managed_capture_active())
    throw std::logic_error("queue operation during graph capture");
  if (!query) return;
  r::CaptureState capture;
  Check(r::StreamGetCaptureState(c.stream, &capture), "query queue capture");
  if (capture != r::CaptureState::Detached)
    throw std::logic_error("use graph-owned resources during capture");
}
// Only terminal failures enter this path. No callbacks, allocation, or
// SDK calls under the lock, including during process teardown.
std::atomic_flag diag_lock = ATOMIC_FLAG_INIT;
ExecutionDiagnostics diagnostics;
struct DiagLock {
  DiagLock() {
    while (diag_lock.test_and_set(std::memory_order_acquire)) {
    }
  }
  ~DiagLock() { diag_lock.clear(std::memory_order_release); }
};
void report(CleanupIssue issue, const ExecutionContext& ctx, std::size_t bytes,
            std::optional<r::Error> status = {}) noexcept {
  DiagLock lock;
  diagnostics.last_device = ctx.device;
  diagnostics.last_generation = ctx.generation;
  diagnostics.last_issue = issue;
  diagnostics.last_status = status;
  diagnostics.quarantined_bytes += bytes;
  switch (issue) {
    case CleanupIssue::QueuePending:
      ++diagnostics.quarantined_queues;
      break;
    case CleanupIssue::GraphPending:
      ++diagnostics.quarantined_graphs;
      break;
    case CleanupIssue::CapturePending:
      ++diagnostics.unconfirmed_captures;
      break;
    case CleanupIssue::NativeClose:
      ++diagnostics.native_close_failures;
      break;
    case CleanupIssue::None:
      break;
  }
}
void validate(const ExecutionContext& c) {
  detail::RequireExplicitStream(c.device, c.stream);
  if (!c.generation) throw std::invalid_argument("nonzero generation required");
}
}  // namespace
void detail::ReportEventClose(const ExecutionContext& c,
                              r::Error status) noexcept {
  report(CleanupIssue::NativeClose, c, 0, status);
}

ExecutionDiagnostics execution_diagnostics() noexcept {
  DiagLock lock;
  return diagnostics;
}

ExecutionContext ExecutionContext::on(Device d, r::Stream stream,
                                      Allocator* a) {
  detail::RequireExplicitStream(d, stream);
  if (auto* bound = dynamic_cast<StreamBoundAllocator*>(a);
      bound && bound->allocation_stream() != stream)
    throw std::invalid_argument("context allocator stream mismatch");
  static std::atomic<std::uint64_t> generation{1};
  return {d, stream, generation.fetch_add(1, std::memory_order_relaxed), a};
}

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
  detail::DeviceScope guard(type, device.index());
  if (!guard.active()) {
    out.status = static_cast<r::Error>(1);
    return out;
  }
  out.device_available = true;
  out.device_synchronize = r::IsDeviceSynchronizeSupported();
  out.events = true;
  out.memory_info = r::MemorySupport(type).memory_info;
  const auto features = r::QueryExtensionCapabilities(&out.status);
  out.async_allocation = features.async_allocation;
  out.stream_priority = features.stream_priority;
  out.graph_task_update = features.graph_task_update;
  out.graph = type == Native::kDeviceType && Native::SupportsGraphCapture();
  return out;
}

Storage ExecutionContext::workspace(std::size_t bytes,
                                    std::size_t alignment) const {
  validate(*this);
  if (auto* bound = dynamic_cast<StreamBoundAllocator*>(allocator);
      bound && bound->allocation_stream() != stream)
    throw std::invalid_argument(
        "workspace allocator belongs to another stream");
  auto s = allocator ? allocator->allocate(device, bytes)
                     : Storage::allocate(device, bytes);
  if (!s.valid() || s.device() != device || s.capacity() < bytes ||
      !aligned(s.data(), alignment) || s.access() != Access::ReadWrite)
    throw std::invalid_argument("workspace contract");
  return s.region(0, bytes);
}
void ExecutionContext::wait(const Completion& producer) const {
  validate(*this);
  if (!producer.state_) throw std::logic_error("empty completion");
  if (detail::managed_capture_active())
    throw std::logic_error("external completion during capture");
  if (producer.state_->succeeded.load(std::memory_order_acquire)) return;
  auto state = producer.state_;
  // A CPU producer has already completed inline. A CPU consumer performs
  // the normal host wait. Never pass a managed event across backend types.
  if (device.type() == Type::kCpu || state->ctx.device.type() == Type::kCpu) {
    producer.wait();
    return;
  }
  // A host observer may be blocked waiting for this producer. Only
  // serialize with the ownership transfer that consumes the event.
  {
    std::lock_guard<std::mutex> lock(state->ownership);
    if (state->event) return wait(state->ctx.device, state->event);
  }
  // The event is consumed only after completion is proven.
  std::lock_guard<std::mutex> lock(state->observer);
  if (state->cleanup) Check(*state->cleanup, "producer completion cleanup");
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
    detail::DeviceScope guard(device.type(), device.index(), true);
    Check(r::StreamWaitEvent(stream, producer, 0), "stream dependency");
    return;
  }
  if (source.type() != Type::kCpu && device.type() != Type::kCpu)
    throw std::invalid_argument("incompatible event backend");
  if (detail::managed_capture_active())
    throw std::logic_error("host dependency during graph capture");
  // CPU work is synchronous. Never pass its timestamp to an accelerator.
  detail::DeviceScope guard(source.type(), source.index(), true);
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
  std::shared_ptr<detail::Reclaimer> reclaimer;
  std::size_t max_batches, max_bytes;
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  bool detached = false;
  bool query_capture = false;
  r::GraphContext native;
  std::optional<unsigned long long> stream_id;
  void require_context() const {
    // Some SDKs forbid stream ID queries during capture.
    require_eager(query_capture, ctx);
    if (stream_id) {
      unsigned long long current{};
      Check(r::StreamGetId(ctx.stream, &current),
            "query queue stream identity");
      if (current != *stream_id)
        throw std::invalid_argument("stale queue stream");
    }
    if (!native.valid()) return;
    // The stream is borrowed and cannot be replaced during this queue's
    // lifetime. Only the thread's current context can change between calls.
    auto current = r::AllocationContext(ctx.device);
    if (!current.valid()) current = r::PoolContext(ctx.stream);
    if (!current.valid() || native.context != current.context ||
        native.device != current.device)
      throw std::invalid_argument("foreign queue context");
  }
  std::size_t count = 0, bytes = 0;
  struct Entry {
    State* state;

    Resources resources;

    Entry(State& s, Resources&& r) noexcept
        : state(&s), resources(std::move(r)) {
      ++state->count;
      state->bytes += resources.bytes_;
    }

    // Growing the batch transfers the charge along with the owners.
    Entry(Entry&& other) noexcept
        : state(std::exchange(other.state, nullptr)),
          resources(std::move(other.resources)) {}

    ~Entry() {
      if (!state) return;
      --state->count;
      state->bytes -= resources.bytes_;
      // An external deleter can select another device. Restore the queue
      // backend before inspecting or destroying the next event.
      detail::DeviceScope guard(state->ctx.device.type(),
                                state->ctx.device.index());
      resources.owners_.clear();
    }
  };
  detail::CompletionQueue<r::Stream, r::Event, Entry, detail::EventOps,
                          BatchMarker>
      queue;
  struct Checkpoint {
    Completion completion;
    std::size_t bytes;
    bool retirement;
  };
  std::deque<Checkpoint> tracked;
  std::size_t retirements = 0;
  // Only the most recent submission can lack a marker. Its checkpoint
  // owns this state and no external handle has escaped yet.
  Completion::State* unrecorded = nullptr;

  void record_submission() {
    unrecorded->record();
    unrecorded = nullptr;
  }

  void track(const Completion& completion, std::size_t retained,
             bool retirement = false) {
    tracked.push_back({completion, retained, retirement});
    completion.state_->reclaimer = reclaimer;
    if (retirement) ++retirements;
    ++count;
    bytes += retained;
  }

  enum class Collection { Opportunistic, Poll, Capacity, Drain };
  struct CollectionPass {
    bool force;
    std::exception_ptr failure;
    bool prefix_complete = false;
  };

  std::optional<r::Error> finish_checkpoint(Completion::State& checkpoint,
                                            bool block, bool prefix_complete) {
    using Evidence = Completion::State::Evidence;
    auto evidence = Evidence::Event;
    if (&checkpoint == unrecorded && prefix_complete) {
      evidence = Evidence::CompletedStream;
    } else if (&checkpoint == unrecorded) {
      detail::SdkPhase permit;
      if (permit.active) {
        record_submission();
      } else if (BatchMarker::completed(ctx.stream, block)) {
        // A throwing callback never exported this checkpoint. The stream
        // boundary covers its prefix, not the unrecorded event.
        evidence = Evidence::CompletedStream;
      } else {
        return std::nullopt;
      }
    }
    return checkpoint.finish(block, true, evidence);
  }

  void scan(CollectionPass& pass, bool block) {
    auto keep = tracked.begin();
    auto it = keep;
    while (it != tracked.end()) {
      auto* checkpoint = it->completion.state_.get();
      bool confirmed = false;
      try {
        // After a failed wait, only poll independent checkpoints.
        auto result = finish_checkpoint(*checkpoint, block && !pass.failure,
                                        pass.prefix_complete);
        if (!result) {
          // Seal a failed submission even behind a pending event. Otherwise
          // a FIFO wait may block on a marker placed after later work.
          if (!pass.force && !unrecorded && !pass.failure) break;
        } else {
          if (checkpoint == unrecorded) unrecorded = nullptr;
          confirmed = true;
          Check(*result, "destroy completion event");
        }
      } catch (...) {
        if (!pass.failure) pass.failure = std::current_exception();
      }
      // A forced scan can finish many entries behind a busy observer.
      // Compact survivors once, preserving their submission order.
      if (!confirmed) {
        if (keep != it) *keep = std::move(*it);
        ++keep;
        ++it;
        continue;
      }
      // Even a destroy error consumes a confirmed event.
      --count;
      if (it->retirement) --retirements;
      bytes -= it->bytes;
      if (it == tracked.begin()) {
        tracked.pop_front();
        keep = it = tracked.begin();
      } else {
        it->completion.release();
        ++it;
      }
    }
    if (keep != it) tracked.erase(keep, it);
  }

  // Graph events and ordinary batches can precede each other and even
  // depend on each other's deleters. Poll until blocking waits are safe.
  void resolve_order(CollectionPass& pass) {
    auto delay = std::chrono::microseconds(1);
    scan(pass, false);
    while (!pass.failure && !tracked.empty() && count > 1 &&
           (retirements || !queue.empty())) {
      if (!queue.empty()) {
        try {
          queue.collect_known(false, true);
        } catch (...) {
          pass.failure = std::current_exception();
          scan(pass, false);
          throw;
        }
      }
      if (count <= 1) break;
      // Neither prefix has a marker. A failed sync leaves both owners
      // and the retry marker intact.
      if (unrecorded && tracked.size() == 1 && queue.only_open(ctx.stream)) {
        pass.prefix_complete = BatchMarker::completed(ctx.stream, true);
        queue.confirm_open();
        break;
      }
      std::this_thread::sleep_for(delay);
      delay = std::min(delay * 2, std::chrono::microseconds(1000));
      scan(pass, false);
    }
  }

  void collect(Collection mode) {
    const bool final = mode == Collection::Drain;
    const bool wait = final || mode == Collection::Capacity;
    CollectionPass pass{mode != Collection::Opportunistic || queue.deferred(),
                        nullptr};
    detail::Reclaimer::Scope retire(reclaimer.get());
    if (wait) resolve_order(pass);
    try {
      queue.collect_known(wait && !pass.failure, pass.force || pass.failure);
    } catch (...) {
      if (!pass.failure) pass.failure = std::current_exception();
    }
    if (!wait || !pass.failure) scan(pass, wait);
    if (pass.failure) std::rethrow_exception(pass.failure);
    // Capacity collection recycles events. Only a drain closes them.
    if (final) queue.close_events();
  }

  void maintain(bool wait) {
    if (!reclaimer) return;
    Check(reclaimer->collect_handles(wait), "retire SDK handles");
    if (!wait) reclaimer->check_pressure(max_batches, max_bytes);
  }

  bool full(std::size_t incoming) const {
    return count >= max_batches || bytes > max_bytes ||
           incoming > max_bytes - bytes;
  }

  // A callback may drop the last queue owner. The active operation keeps
  // State alive until the scope and any local resources have been released.
  static void dispose(State* s) noexcept {
    if (!s->queue.drained() || !s->tracked.empty() ||
        (s->reclaimer && s->reclaimer->has_handles())) {
      try {
        detail::DeviceScope guard(s->ctx.device.type(), s->ctx.device.index(),
                                  true);
        s->require_context();
        s->collect(Collection::Drain);
        s->maintain(true);
      } catch (...) {
        if (!s->queue.drained() || !s->tracked.empty()) {
          // Quarantine only unconfirmed owners. An already retired
          // allocation must not be stranded by a later failed marker.
          if (s->reclaimer) s->reclaimer->drain();
          std::optional<r::Error> status;
          try {
            throw;
          } catch (const detail::NativeError& ex) {
            status = ex.status;
          } catch (...) {
          }
          report(CleanupIssue::QueuePending, s->ctx, s->bytes, status);
          std::fputs("InfiniRT completion unknown, resources quarantined\n",
                     stderr);
          return;
        }
        std::fputs("InfiniRT completion event destruction failed\n", stderr);
      }
    }
    delete s;
  }
  struct Scope {
    State& s;
    explicit Scope(State& x) : s(x) {
      if (s.busy.test_and_set(std::memory_order_acquire))
        throw std::logic_error("concurrent or reentrant queue operation");
    }
    ~Scope() {
      if (s.detached)
        State::dispose(&s);
      else
        s.busy.clear(std::memory_order_release);
    }
  };
};
const r::GraphContext& CompletionQueue::copy_context() const {
  return state().native;
}

CompletionQueue::CompletionQueue(ExecutionContext ctx, std::size_t batches,
                                 std::size_t bytes) {
  validate(ctx);
  // Every enabled device supports completion events. Do not query unrelated
  // allocator and graph attributes twice for each short-lived copy queue.
  int count = 0;
  const auto type = ctx.device.type();
  if (!batches || !bytes || !enabled(type, AllDeviceTypes{}) ||
      r::GetDeviceCount(type, &count) != r::kSuccess ||
      ctx.device.index() < 0 || ctx.device.index() >= count)
    throw std::invalid_argument("completion queue unavailable");
  detail::DeviceScope guard(type, ctx.device.index(), true);
  const auto features = r::GetExtensionCapabilities();
  require_eager(features.capture_query, ctx);
  state_.reset(new State{ctx, batches, bytes});
  if (ctx.device.type() != Type::kCpu) {
    if (features.stream_context || features.current_context) {
      state_->native = r::PoolContext(ctx.stream);
      if (!state_->native.valid())
        throw std::invalid_argument("unknown or foreign queue stream context");
    }
    if (features.stream_id)
      Check(r::StreamGetId(ctx.stream, &state_->stream_id.emplace()),
            "bind queue stream identity");
    state_->reclaimer = std::make_shared<detail::Reclaimer>(ctx.device);
  }
  state_->query_capture = features.capture_query;
}
void CompletionQueue::submit(Resources incoming,
                             const std::function<void()>& work) {
  submit_impl(std::move(incoming), work, false);
}

Completion CompletionQueue::submit_async(Resources incoming,
                                         const std::function<void()>& work) {
  return submit_impl(std::move(incoming), work, true);
}

Completion CompletionQueue::submit_impl(Resources incoming,
                                        const std::function<void()>& work,
                                        bool track) {
  if (detail::recording) {
    // The by-value argument may be the last owner, including an opaque
    // external deleter. Hand it to the recorder before rejecting the call.
    detail::recording->rejected.push_back(std::move(incoming));
    throw std::logic_error("queue operation during graph capture");
  }
  auto& s = state();
  detail::DeviceScope guard(s.ctx.device.type(), s.ctx.device.index(), true);
  Resources pending = std::move(incoming);
  State::Scope scope(s);
  Resources resources = std::move(pending);
  resources.validate(s.ctx.device);
  s.require_context();
  if (s.ctx.device.type() == Type::kCpu) {
    auto ready = track ? Completion(s.ctx) : Completion{};
    work();
    return ready;
  }

  const auto bytes = resources.bytes_;
  s.collect(s.full(bytes) ? State::Collection::Poll
                          : State::Collection::Opportunistic);
  if (s.count && s.full(bytes)) s.collect(State::Collection::Capacity);
  s.maintain(false);
  if (s.unrecorded || s.queue.deferred())
    throw std::runtime_error(
        "checkpoint temporarily unavailable, retry submission");
  if (!track) {
    s.queue.retire(s.ctx.stream, s, std::move(resources));
    work();
    return {};
  }

  Completion result(s.ctx);
  result.state_->prepare();
  result.state_->owner = std::make_shared<Resources>(std::move(resources));
  // Reserve before work. A callback can enqueue a prefix and then throw.
  // On failure the next collection records the marker without repeating work.
  s.track(result, bytes);
  s.unrecorded = result.state_.get();
  {
    detail::DeviceScope callback(s.ctx.device.type(), s.ctx.device.index(),
                                 true);
    work();
  }
  require_eager(s.query_capture, s.ctx);
  s.record_submission();
  return result;
}

QueueStats CompletionQueue::stats() const {
  auto& s = state();
  State::Scope scope(s);
  return {s.count, s.bytes, s.unrecorded || s.queue.deferred()};
}
void CompletionQueue::poll() {
  auto& s = state();
  State::Scope scope(s);
  detail::DeviceScope guard(s.ctx.device.type(), s.ctx.device.index(), true);
  s.require_context();
  s.collect(State::Collection::Poll);
  if (s.reclaimer)
    Check(s.reclaimer->collect_handles(false), "retire SDK handles");
}
void CompletionQueue::drain() {
  auto& s = state();
  State::Scope scope(s);
  detail::DeviceScope guard(s.ctx.device.type(), s.ctx.device.index(), true);
  s.require_context();
  s.collect(State::Collection::Drain);
  s.maintain(true);
  if (s.reclaimer) {
    const auto result = s.reclaimer->drain();
    if (result.failures)
      throw std::runtime_error(
          "physical cleanup failed: error=" +
          std::to_string(static_cast<long long>(result.status)) +
          ", failures=" + std::to_string(result.failures) +
          ", bytes=" + std::to_string(result.bytes));
  }
}
CompletionQueue::State& CompletionQueue::state() const {
  if (!state_) throw std::logic_error("queue destruction in progress");
  return *state_;
}

CompletionQueue::~CompletionQueue() noexcept {
  auto* s = state_.release();
  // The final owner may be reset inside a submission. In that case the
  // active scope takes over cleanup after work and event recording finish.
  if (s->busy.test_and_set(std::memory_order_acquire))
    s->detached = true;
  else
    State::dispose(s);
}

#ifdef INFINI_RT_HAS_GRAPH_API
struct detail::GraphState : detail::HandleNode {
  GraphState(ExecutionContext c, Resources inputs)
      : ctx(c), resources(std::move(inputs)) {}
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
  Completion last;
  // Untransferred replays have no queue yet. Their native events must
  // observe the same close/free exclusion as submitted work.
  std::shared_ptr<Reclaimer> replay_cleanup;
  std::shared_ptr<Reclaimer> replay_destination() {
    if (!replay_cleanup)
      replay_cleanup = std::make_shared<Reclaimer>(ctx.device);
    else
      Check(replay_cleanup->collect_handles(false), "retire replay events");
    replay_cleanup->check_replay_capacity();
    return replay_cleanup;
  }
  // While recording, own graphs retired by the callback without allocating
  // in a destructor. On an unconfirmed end the whole chain stays quarantined.
  std::unique_ptr<GraphState> retired;
  CaptureRetirements retirements;
  static void dispose(std::unique_ptr<GraphState> state) noexcept {
    detail::DeviceScope guard(state->ctx.device.type(),
                              state->ctx.device.index());
    std::optional<r::Error> status;
    if (guard.active() && state->submitted && state->replay_stream_ready())
      status = r::StreamSynchronize(state->ctx.stream);
    if (!guard.active() || (state->submitted && status != r::kSuccess)) {
      report(CleanupIssue::GraphPending, state->ctx,
             state->resources.retained_bytes(), status);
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
  static void retire(GraphState* state) noexcept {
    // Never hold a completion or a logical owner in the native teardown list.
    state->last.release();
    {
      DeviceScope guard(state->ctx.device.type(), state->ctx.device.index());
      state->resources = Resources{};
    }
    state->close = [](HandleNode* node) noexcept {
      std::unique_ptr<GraphState> graph(static_cast<GraphState*>(node));
      return graph->close_native();
    };
    Reclaimer::Scope::retire_graph(state);
  }
  r::Error close_native() noexcept {
    auto first = r::kSuccess;
    if (exec) first = r::GraphExecDestroy(std::exchange(exec, nullptr));
    if (graph) {
      auto status = r::GraphDestroy(std::exchange(graph, nullptr));
      if (first == r::kSuccess) first = status;
    }
    if (first != r::kSuccess) report(CleanupIssue::NativeClose, ctx, 0, first);
    return first;
  }
  ~GraphState() {
    if (close_native() != r::kSuccess)
      std::fputs("InfiniRT graph destruction failed\n", stderr);
  }
};
CapturedGraph::CapturedGraph(std::unique_ptr<State> s) : state_(std::move(s)) {}
CapturedGraph CapturedGraph::capture(ExecutionContext c, Resources resources,
                                     const std::function<void()>& record) {
  validate(c);
  detail::DeviceScope guard(c.device.type(), c.device.index(), true);
  Resources inputs = std::move(resources);
  inputs.validate(c.device);
  if (!capabilities(c.device).graph)
    throw std::invalid_argument("graph capture unsupported");
  std::unique_ptr<State> state(new State{c, std::move(inputs)});
  const auto features = r::GetExtensionCapabilities();
  if ((features.current_context || Native::kGraphRequiresContext) &&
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
    state->retirements.graph = state.get();
    detail::CaptureScope capture(state->retirements);
    Check(r::StreamBeginCapture(
              c.stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal),
          "begin capture");
    try {
      detail::DeviceScope callback(c.device.type(), c.device.index(), true);
      record();
    } catch (...) {
      error = std::current_exception();
    }
    end = r::StreamEndCaptureChecked(c.stream);
  }
  state->graph = end.graph;
  if (end.state != r::CaptureState::Detached) {
    report(CleanupIssue::CapturePending, c, state->resources.retained_bytes(),
           end.status);
    (void)state.release();
    throw std::runtime_error(
        "unconfirmed capture end, stream and resources quarantined");
  }
  {
    detail::DeviceScope restore(c.device.type(), c.device.index());
    state->retirements.release();
  }
  state->release_retired();
  if (error) std::rethrow_exception(error);
  Check(end.status, "end capture");
  if (!state->graph) throw std::runtime_error("capture returned no graph");
  Check(r::GraphInstantiate(&state->exec, state->graph), "instantiate graph");
  return CapturedGraph(std::move(state));
}
void CapturedGraph::launch(const ExecutionContext& c) { launch_impl(c, false); }
Completion CapturedGraph::launch_async(const ExecutionContext& c) {
  return launch_impl(c, true);
}
Completion CapturedGraph::launch_impl(const ExecutionContext& c, bool track) {
  if (!state_) throw std::logic_error("released graph");
  auto& s = *state_;
  if (s.failed || c.device != s.ctx.device || c.stream != s.ctx.stream ||
      c.generation != s.ctx.generation)
    throw std::logic_error("stale graph context");
  detail::DeviceScope guard(c.device.type(), c.device.index(), true);
  if (!s.replay_stream_ready())
    throw std::logic_error("foreign or capturing graph context");
  Completion result;
  if (track) {
    result = Completion::State::replay(s.ctx);
    result.state_->reclaimer = s.replay_destination();
    result.state_->prepare();
  }
  s.last.release();
  s.submitted = true;
  s.failed = true;
  Check(r::GraphLaunch(s.exec, c.stream), "launch graph");
  s.failed = false;
  if (track) {
    result.state_->record();
    s.last = result;
  }
  return result;
}

Completion CapturedGraph::last_completion() {
  if (!state_ || state_->failed) throw std::logic_error("unavailable graph");
  auto& s = *state_;
  if (!s.submitted || s.last.valid()) return s.last;
  detail::DeviceScope guard(s.ctx.device.type(), s.ctx.device.index(), true);
  if (!s.replay_stream_ready())
    throw std::logic_error("foreign or capturing graph context");
  auto destination = s.replay_destination();
  detail::SdkPhase permit;
  if (!permit.active) {
    if (!BatchMarker::completed(s.ctx.stream, false))
      throw std::runtime_error(
          "graph checkpoint temporarily unavailable, retry observation");
    s.last = Completion(s.ctx);
    return s.last;
  }
  auto result = Completion::State::replay(s.ctx);
  result.state_->reclaimer = std::move(destination);
  result.state_->prepare();
  result.state_->record();
  s.last = result;
  return result;
}

Completion CapturedGraph::release_async(CompletionQueue& queue) {
  if (!state_ || state_->failed) throw std::logic_error("unavailable graph");
  auto& q = queue.state();
  CompletionQueue::State::Scope scope(q);
  auto& s = *state_;
  if (s.ctx.device != q.ctx.device || s.ctx.stream != q.ctx.stream ||
      s.ctx.generation != q.ctx.generation)
    throw std::logic_error("graph retirement context mismatch");
  detail::DeviceScope guard(s.ctx.device.type(), s.ctx.device.index(), true);
  if (!s.replay_stream_ready())
    throw std::logic_error("foreign or capturing graph context");
  q.require_context();
  q.maintain(false);
  detail::Reclaimer::Scope retire(q.reclaimer.get());
  Completion result = s.submitted ? last_completion() : Completion(s.ctx);
  auto handoff = [&] {
    if (s.replay_cleanup) {
      s.replay_cleanup->handoff(q.reclaimer);
      s.replay_cleanup.reset();
    }
  };
  // Once the event has completed the graph is safe to retire. Preserve
  // any destruction error on the returned handle and all replay copies.
  if (result.state_->finish(false).has_value()) {
    handoff();
    State::retire(state_.release());
    return result;
  }

  const auto bytes = s.resources.bytes_;
  // Collecting unrelated work here could run a deleter that relaunches
  // this graph after we took its last checkpoint. Let the caller poll.
  if (q.count && q.full(bytes))
    throw std::logic_error("graph retirement queue full");
  auto& checkpoint = *result.state_;
  std::unique_lock<std::mutex> lock(checkpoint.ownership);
  if (!checkpoint.event) {
    lock.unlock();
    handoff();
    State::retire(state_.release());
    return result;
  }
  // Reserve both allocations before moving the graph. Do not create a
  // graph -> checkpoint -> graph ownership cycle.
  using Retirement = std::unique_ptr<State, decltype(&State::retire)>;
  auto retired = std::make_shared<Retirement>(nullptr, State::retire);
  q.track(result, bytes, true);
  handoff();
  s.last.release();
  retired->reset(state_.release());
  checkpoint.owner = std::move(retired);
  return result;
}

CapturedGraph::~CapturedGraph() noexcept {
  if (!state_) return;
  if (auto* recording = detail::recording) {
    state_->retired = std::move(recording->graph->retired);
    recording->graph->retired = std::move(state_);
    return;
  }
  State::dispose(std::move(state_));
}
#endif
}  // namespace infini::rt

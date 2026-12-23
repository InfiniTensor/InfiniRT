#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <memory>
#include <stdexcept>
#include <thread>

#include "device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(bool ok) {
  if (!ok) throw std::runtime_error("multi-stream pool safety check failed");
}

template <class F>
void rejected(F operation) {
  try {
    operation();
  } catch (const std::logic_error&) {
    return;
  }
  throw std::runtime_error("expected operation to be rejected");
}

void cpu_deleter_reentry() {
  CompletionQueue queue({Device{}, nullptr, 1});
  struct Cancel {};
  for (bool cancel : {false, true}) {
    bool blocked = false, cancelled = false;
    Resources batch;
    batch.hold(std::shared_ptr<void>(nullptr, [&](void*) {
      try {
        queue.submit({}, [] {});
      } catch (const std::logic_error&) {
        blocked = true;
      }
    }));
    try {
      queue.submit(std::move(batch), [&] {
        if (cancel) throw Cancel{};
      });
    } catch (const Cancel&) {
      cancelled = true;
    }
    check(blocked && cancelled == cancel);
    queue.drain();
  }
}

#if defined(cudaStreamPerThread) || defined(cudaStreamLegacy)
void default_stream_rejection(Device device) {
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream stream{};
  check(r::StreamCreate(&stream) == r::kSuccess);
  {
    MultiStreamMemoryPool pool(device);
    auto* live = pool.allocate(256, stream);
    auto verify = [&](r::Stream special) {
      rejected([&] { CompletionQueue queue({device, special, 1}); });
      rejected([&] { (void)pool.allocate(256, special); });
      rejected([&] { pool.record_use(live, special); });
    };
#ifdef cudaStreamPerThread
    verify(cudaStreamPerThread);
#endif
#ifdef cudaStreamLegacy
    verify(cudaStreamLegacy);
#endif
    pool.release(live);
    pool.trim();
  }
  check(r::StreamDestroy(stream) == r::kSuccess);
}
#endif

void queue_handoff(ExecutionContext ctx) {
  auto q = std::make_unique<CompletionQueue>(ctx);
  bool submitted = false;
  std::weak_ptr<int> owner;
  std::thread worker([&] {
    auto token = std::make_shared<int>(1);
    owner = token;
    Resources batch;
    batch.hold(token);
    q->submit(std::move(batch), [&] {
      submitted = true;
      rejected([&] { q->poll(); });
      std::thread other([&] { rejected([&] { q->drain(); }); });
      other.join();
    });
  });
  worker.join();
  check(submitted);
  q->drain();
  check(owner.expired());
  std::thread cleanup([&] { q.reset(); });
  cleanup.join();
}

#ifdef INFINI_RT_HAS_GRAPH_API
void graph_retirement(ExecutionContext old, ExecutionContext active,
                      bool cancel) {
  std::weak_ptr<void> first, second;
  auto make = [&](std::weak_ptr<void>& token) {
    auto storage = old.workspace(256);
    token = storage.retain();
    Resources resources;
    resources.hold(storage);
    return std::unique_ptr<CapturedGraph>(new CapturedGraph(
        CapturedGraph::capture(old, std::move(resources), [&] {
          check(r::MemsetAsync(const_cast<void*>(storage.data()), 1, 256,
                               old.stream) == r::kSuccess);
        })));
  };
  auto unused = make(first);
  auto launched = make(second);
  launched->launch(old);
  auto dst = active.workspace(256);
  auto* ptr = const_cast<void*>(dst.data());
  Resources resources;
  resources.hold(dst);
  struct Cancel {};
  bool cancelled = false;
  try {
    auto graph = CapturedGraph::capture(active, std::move(resources), [&] {
      unused.reset();
      launched.reset();
      check(!first.expired() && !second.expired());
      check(r::MemsetAsync(ptr, 7, 256, active.stream) == r::kSuccess);
      if (cancel) throw Cancel{};
    });
    check(first.expired() && second.expired());
    graph.launch(active);
    check(r::StreamSynchronize(active.stream) == r::kSuccess);
    unsigned char value = 0;
    check(r::Memcpy(&value, ptr, 1, r::kMemcpyDeviceToHost) == r::kSuccess);
    check(value == 7);
  } catch (const Cancel&) {
    cancelled = true;
  }
  check(cancelled == cancel);
  check(first.expired() && second.expired());
}

void historical_stream(Device device) {
  DeviceGuard guard(device.type(), device.index(), true);
  if (!capabilities(device).graph) return;
  r::Stream a{}, b{};
  check(r::StreamCreate(&a) == r::kSuccess);
  check(r::StreamCreate(&b) == r::kSuccess);
  queue_handoff({device, a, 1});
  graph_retirement({device, a, 1}, {device, b, 2}, false);
  graph_retirement({device, a, 1}, {device, b, 2}, true);
  {
    MultiStreamMemoryPool pool(device);
    auto* retired = pool.allocate(256, a);
    pool.release(retired);
    check(r::StreamSynchronize(a) == r::kSuccess);
    auto scratch = Storage::allocate(device, 256);
    auto* ptr = const_cast<void*>(scratch.data());
    auto record = [&] {
      check(r::MemsetAsync(ptr, 1, 256, a) == r::kSuccess);
      rejected([&] { pool.trim(); });
      // A miss on B must not record a retirement event on captured A.
      rejected([&] { (void)pool.allocate(256, b); });
    };
    if (r::GetExtensionCapabilities().capture_query) {
      check(r::StreamBeginCapture(
                a, r::StreamCaptureMode::kStreamCaptureModeThreadLocal) ==
            r::kSuccess);
      record();
      auto end = r::StreamEndCaptureChecked(a);
      check(end.status == r::kSuccess && end.graph);
      r::GraphExec exec{};
      check(r::GraphInstantiate(&exec, end.graph) == r::kSuccess);
      check(r::GraphLaunch(exec, a) == r::kSuccess);
      check(r::StreamSynchronize(a) == r::kSuccess);
      check(r::GraphExecDestroy(exec) == r::kSuccess);
      check(r::GraphDestroy(end.graph) == r::kSuccess);
    } else {
      Resources resources;
      resources.hold(scratch);
      auto graph =
          CapturedGraph::capture({device, a, 1}, std::move(resources), record);
      graph.launch({device, a, 1});
    }
    unsigned char value = 0;
    check(r::Memcpy(&value, ptr, 1, r::kMemcpyDeviceToHost) == r::kSuccess);
    check(value == 1);
    pool.trim();
    pool.release(pool.allocate(256, b));
    pool.trim();

    auto* live = pool.allocate(256, b);
    ReusableMemoryPool single(device);
    ExecutionContext ctx{device, a, 1};
    CompletionQueue queue(ctx);
    auto work = [&] { check(r::MemsetAsync(ptr, 2, 256, a) == r::kSuccess); };
    Resources owned;
    owned.hold(scratch);
    auto prior = CapturedGraph::capture(ctx, std::move(owned), work);
    Resources inputs;
    inputs.hold(scratch);
    auto graph = CapturedGraph::capture(ctx, std::move(inputs), [&] {
      rejected([&] { pool.record_use(live, a); });
      rejected([&] { pool.release(live); });
      rejected([&] { pool.trim(); });
      rejected([&] { single.trim(); });
      rejected([&] { (void)single.allocate_on_stream(1024, b); });
      rejected([&] { prior.launch(ctx); });
      rejected([&] { queue.submit({}, [] {}); });
      rejected([&] { queue.poll(); });
      rejected([&] { queue.drain(); });
      bool grew = true;
      try {
        (void)single.allocate(1024);
      } catch (const std::exception&) {
        grew = false;
      }
      check(!grew);
      work();
    });
    prior.launch(ctx);
    graph.launch(ctx);
    check(r::StreamSynchronize(a) == r::kSuccess);
    check(r::Memcpy(&value, ptr, 1, r::kMemcpyDeviceToHost) == r::kSuccess);
    check(value == 2);
    pool.release(live);
    pool.trim();
  }
  check(r::StreamDestroy(b) == r::kSuccess);
  check(r::StreamDestroy(a) == r::kSuccess);
}
#endif
}  // namespace

int main(int argc, char** argv) {
  if (test::RunHostTests(argc, argv)) {
    cpu_deleter_reentry();
    queue_handoff({Device{}, nullptr, 1});
    MultiStreamMemoryPool pool(Device{});
    auto* first = pool.allocate(1 << 20, nullptr);
    pool.release(first);
    for (int i = 0; i < 17; ++i) {
      auto* next = pool.allocate(1 << 20, nullptr);
      check(next == first);
      pool.release(next);
    }
    pool.trim();
    return 0;
  }
  Device device(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(device.type())) return status;
#if defined(cudaStreamPerThread) || defined(cudaStreamLegacy)
  default_stream_rejection(device);
#endif
#ifdef INFINI_RT_HAS_GRAPH_API
  historical_stream(device);
#endif
}

#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/memory_manager.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "device_probe.h"

#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
extern "C" int launch_graph_neg(void*, const float*, float*, int);
#elif defined(TEST_CNNL)
#include <cnnl.h>
#elif defined(TEST_MCBLAS)
#include <mcblas/mcblas.h>
#elif defined(WITH_ASCEND) && __has_include(<aclnnop/aclnn_neg.h>)
#define TEST_ACLNN
#include <aclnnop/aclnn_neg.h>
#include <dlfcn.h>
#endif

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
using namespace std::chrono_literals;
constexpr int n = 4096, bytes = n * sizeof(float), rounds = 32;

void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
void ok(r::Error status) {
  if (status != r::kSuccess)
    throw std::runtime_error("graph runtime status " + std::to_string(status));
}
void copy_device(void* dst, const void* src, r::Stream s) {
  ok(r::MemcpyAsync(dst, src, bytes, r::kMemcpyDeviceToDevice, s));
}

// All input elements are negative. The portable fallback tests data movement;
// Ascend task-group replacement is also tested in test_ascend_extensions.
struct Operation {
#if defined(TEST_CNNL)
  cnnlHandle_t handle{};
  cnnlTensorDescriptor_t desc{};
  explicit Operation(r::Stream s) {
    require(!cnnlCreate(&handle) &&
                !cnnlSetQueue(handle, static_cast<cnrtQueue_t>(s)) &&
                !cnnlCreateTensorDescriptor(&desc) &&
                !cnnlSetTensorDescriptor(desc, CNNL_LAYOUT_ARRAY,
                                         CNNL_DTYPE_FLOAT, 1, &n),
            "CNNL setup");
  }
  ~Operation() {
    cnnlDestroyTensorDescriptor(desc);
    cnnlDestroy(handle);
  }
  static constexpr const char* name = "cnnlAbs";
#elif defined(TEST_MCBLAS)
  mcblasHandle_t handle{};
  float scale = -1.0f;
  explicit Operation(r::Stream s) {
    require(!mcblasCreate(&handle) &&
                !mcblasSetStream(handle, static_cast<mcStream_t>(s)),
            "mcBLAS setup");
  }
  ~Operation() { mcblasDestroy(handle); }
  static constexpr const char* name = "mcblasSscal";
#elif defined(TEST_ACLNN)
  static constexpr const char* name = "aclnnNeg";
  void* ops = dlopen("libopapi.so", RTLD_NOW | RTLD_LOCAL);
  decltype(&aclCreateTensor) tensor{};
  decltype(&aclDestroyTensor) destroy{};
  decltype(&aclnnNegGetWorkspaceSize) plan{};
  decltype(&aclnnNeg) neg{};
  aclTensor *input{}, *output{};
  uint64_t capacity = 0;
  void* workspace = nullptr;
  explicit Operation(r::Stream) {
    require(ops, "load ACLNN");
    tensor = reinterpret_cast<decltype(tensor)>(dlsym(ops, "aclCreateTensor"));
    destroy =
        reinterpret_cast<decltype(destroy)>(dlsym(ops, "aclDestroyTensor"));
    plan = reinterpret_cast<decltype(plan)>(
        dlsym(ops, "aclnnNegGetWorkspaceSize"));
    neg = reinterpret_cast<decltype(neg)>(dlsym(ops, "aclnnNeg"));
    require(tensor && destroy && plan && neg, "resolve ACLNN Neg");
  }
  ~Operation() {
    if (input) destroy(input);
    if (output) destroy(output);
    if (workspace) r::Free(workspace);
    dlclose(ops);
  }
#else
  explicit Operation(r::Stream) {}
#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
  static constexpr const char* name = "neg";
#else
  static constexpr const char* name = "copy";
#endif
#endif
#if defined(WITH_NVIDIA) || defined(WITH_HYGON) || defined(TEST_CNNL) || \
    defined(TEST_MCBLAS) || defined(TEST_ACLNN)
  static constexpr bool computes = true;
#else
  static constexpr bool computes = false;
#endif
  void operator()(r::Stream s, float* in, float* out) {
#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
    require(!launch_graph_neg(s, in, out, n), "neg launch");
#elif defined(TEST_CNNL)
    require(!cnnlAbs(handle, desc, in, desc, out), "cnnlAbs");
#elif defined(TEST_MCBLAS)
    copy_device(out, in, s);
    require(!mcblasSscal(handle, n, &scale, out, 1), "mcblasSscal");
#elif defined(TEST_ACLNN)
    const bool warmup = !input;
    if (warmup) {
      constexpr int64_t count = n, stride = 1;
      auto make = [&](void* p) {
        return tensor(&count, 1, ACL_FLOAT, &stride, 0, ACL_FORMAT_ND, &count,
                      1, p);
      };
      input = make(in);
      output = make(out);
      require(input && output, "ACLNN descriptors");
    }
    aclOpExecutor* executor = nullptr;
    uint64_t required = 0;
    require(!plan(input, output, &required, &executor), "plan ACLNN Neg");
    if (warmup && required) {
      capacity = required;
      ok(r::Malloc(&workspace, capacity));
    }
    require(required <= capacity && !neg(workspace, required, executor, s),
            "ACLNN Neg");
#else
    copy_device(out, in, s);
#endif
  }
};

void replay(Device d, MemoryManager& arena, r::Stream a, r::Stream b) {
  Operation op(b);
  r::Event fork{}, join{};
  ok(r::EventCreate(&fork));
  ok(r::EventCreate(&join));
  auto client = arena.bind("graph", a);
  ExecutionContext ctx{d, a, 1, &client}, branch{d, b, 2};
  CompletionQueue queue(ctx);
  auto alloc = [&](int count = 1) {
    return client.allocate_shared(bytes * count);
  };
  auto inputs = alloc(rounds), outputs = alloc(rounds), src = alloc(),
       dst = alloc(), temp = alloc(), hidden = alloc();
  auto* x = reinterpret_cast<float*>(temp.get());
  auto* y = reinterpret_cast<float*>(hidden.get());
  std::vector<float> host(n * rounds), result(host.size());
  for (size_t i = 0; i < host.size(); ++i) host[i] = -float(i + 1);
  ok(r::Memcpy(inputs.get(), host.data(), bytes * rounds,
               r::kMemcpyHostToDevice));
  ok(r::Memcpy(x, host.data(), bytes, r::kMemcpyHostToDevice));
  op(b, x, y);
  ok(r::DeviceSynchronize());
  struct Cancel {};
  try {
    (void)CapturedGraph::capture(ctx, {}, [&] {
      copy_device(x, src.get(), a);
      throw Cancel{};
    });
    throw std::runtime_error("capture cancellation swallowed");
  } catch (Cancel&) {
  }
  Resources pinned;
  pinned.hold(temp);
  pinned.hold(hidden);
  pinned.hold(src);
  pinned.hold(dst);
  auto graph = CapturedGraph::capture(ctx, std::move(pinned), [&] {
    copy_device(x, src.get(), a);
    ok(r::EventRecord(fork, a));
    branch.wait(d, fork);
    op(b, x, y);
    ok(r::EventRecord(join, b));
    ctx.wait(d, join);
    copy_device(dst.get(), y, a);
  });
  temp.reset();
  hidden.reset();
  arena.trim();
  require(client.stats().live_allocations == 6, "graph lost its scratch");
  auto* churn = client.allocate_raw(bytes);
  require(static_cast<void*>(churn) != x && static_cast<void*>(churn) != y,
          "reissued graph scratch");
  client.release(churn);
  Completion first;
  for (int i = 0; i < rounds; ++i) {
    copy_device(src.get(), inputs.get() + i * bytes, a);
    if (!i)
      first = graph.launch_async(ctx);
    else
      graph.launch(ctx);
    copy_device(outputs.get() + i * bytes, dst.get(), a);
  }
  auto last = graph.last_completion();
  require(first.wait_for(10s) && last.wait_for(10s), "replay timeout");
  ok(r::Memcpy(result.data(), outputs.get(), bytes * rounds,
               r::kMemcpyDeviceToHost));
  for (size_t i = 0; i < host.size(); ++i)
    require(result[i] == (Operation::computes ? -host[i] : host[i]),
            "wrong replay output");
  // Timings are informational. Separate submission from the final fence.
  using Clock = std::chrono::steady_clock;
  constexpr int iters = 512;
  auto start = Clock::now();
  for (int i = 0; i < iters; ++i) graph.launch(ctx);
  auto submitted = Clock::now();
  auto retired = graph.release_async(queue);
  require(retired.wait_for(20s), "asynchronous release timeout");
  queue.drain();
  auto end = Clock::now();
  require(client.stats().live_allocations == 4,
          "retired graph still holds scratch");
  ok(r::EventDestroy(join));
  ok(r::EventDestroy(fork));
  std::printf(
      "GRAPH op=%s streams=2 verified=%zu submit_us=%.4f total_us=%.4f\n",
      op.name, host.size(),
      std::chrono::duration<double, std::micro>(submitted - start).count() /
          iters,
      std::chrono::duration<double, std::micro>(end - start).count() / iters);
}

void update(MemoryManager& arena, r::Stream s) {
  auto mem = arena.bind("update", s).allocate_shared(bytes);
  auto record = [&](int value, bool extra) {
    ok(r::StreamBeginCapture(
        s, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
    ok(r::MemsetAsync(mem.get(), value, bytes, s));
    if (extra) ok(r::MemsetAsync(mem.get(), 0, bytes, s));
    auto end = r::StreamEndCaptureChecked(s);
    ok(end.status);
    require(end.graph && end.state == r::CaptureState::Detached,
            "graph not detached");
    return end.graph;
  };
  auto first = record(13, false), second = record(41, false);
  r::GraphExec exec{};
  ok(r::GraphInstantiate(&exec, first));
  auto run = [&](int value) {
    ok(r::MemsetAsync(mem.get(), 0, bytes, s));
    ok(r::GraphLaunch(exec, s));
    ok(r::StreamSynchronize(s));
    std::vector<unsigned char> result(bytes);
    ok(r::Memcpy(result.data(), mem.get(), bytes, r::kMemcpyDeviceToHost));
    require(std::all_of(result.begin(), result.end(),
                        [&](int x) { return x == value; }),
            "wrong updated graph");
  };
  run(13);
  auto caps = r::GetExtensionCapabilities();
  auto status = r::GraphExecUpdate(exec, second);
  if (caps.graph_exec_update) {
    ok(status);
    run(41);
    auto changed = record(0, true);
    require(r::GraphExecUpdate(exec, changed) != r::kSuccess,
            "accepted incompatible topology");
    if (caps.last_error) (void)r::GetLastError();
    run(41);
    ok(r::GraphDestroy(changed));
  } else {
    require(status != r::kSuccess, "unsupported graph update succeeded");
    run(13);
  }
  ok(r::GraphExecDestroy(exec));
  ok(r::GraphDestroy(second));
  ok(r::GraphDestroy(first));
  std::printf("UPDATE exec=%d task=%d recovery=PASS\n", caps.graph_exec_update,
              caps.graph_task_update);
}
}  // namespace
int main() {
  Device d(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(d.type())) return status;
  DeviceGuard guard(d.type(), d.index(), true);
  if (!capabilities(d).graph) return 77;
  r::Stream a{}, b{};
  ok(r::StreamCreate(&a));
  ok(r::StreamCreate(&b));
  {
    constexpr size_t capacity = 8 << 20;
    MemoryManager arena(d, {MemoryPoolPolicy::Arena, capacity});
    replay(d, arena, a, b);
    update(arena, a);
    arena.retire_stream(a);
    arena.retire_stream(b);
    require(!arena.stats().active_allocations &&
                arena.stats().largest_free == capacity,
            "leaked graph storage");
  }
  ok(r::StreamDestroy(b));
  ok(r::StreamDestroy(a));
}

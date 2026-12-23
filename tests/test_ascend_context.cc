#include <infini/rt/execution.h>

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(bool ok, const char* expression, int line) {
  if (!ok) {
    std::fprintf(stderr, "line %d: %s failed\n", line, expression);
    std::exit(1);
  }
}
#define CHECK(expr) check((expr), #expr, __LINE__)
#define OK(expr) CHECK((expr) == 0)

aclrtContext current() {
  aclrtContext context = nullptr;
  OK(aclrtGetCurrentContext(&context));
  CHECK(context);
  return context;
}

void exercise(const ExecutionContext& context, aclrtContext other) {
  const auto original = current();
  const auto caps = capabilities(context.device);
  CHECK(caps.device_available && current() == original);
  CompletionQueue queue(context);
  CHECK(current() == original);
  constexpr std::size_t bytes = 4096;
  auto buffer = context.workspace(bytes);
  CHECK(current() == original);
  auto* ptr = const_cast<void*>(buffer.data());
  Resources resources;
  resources.hold(buffer);
  int runs = 0;
  auto write = [&] {
    CHECK(current() == original);
    OK(r::MemsetAsync(ptr, ++runs, bytes, context.stream));
  };
  auto verify = [&](int expected) {
    queue.drain();
    CHECK(current() == original && runs == expected);
    std::array<unsigned char, bytes> host{};
    OK(r::Memcpy(host.data(), ptr, bytes, r::kMemcpyDeviceToHost));
    for (auto value : host) CHECK(value == expected);
  };
  queue.submit(resources, write);
  verify(1);
  auto done = queue.submit_async(resources, write);
  CHECK(current() == original);
  done.wait();
  verify(2);

  // Neither a switched context nor an exception after enqueue may strand
  // the marker. A retry during drain must never repeat the callback.
  struct Partial {};
  try {
    (void)queue.submit_async(resources, [&] {
      write();
      OK(aclrtSetCurrentContext(other));
      throw Partial{};
    });
    CHECK(false);
  } catch (const Partial&) {
    CHECK(current() == original);
  }
  verify(3);
  queue.submit_async(resources, [&] {
         write();
         OK(aclrtSetCurrentContext(other));
       }).wait();
  verify(4);

#ifdef INFINI_RT_HAS_GRAPH_API
  if (caps.graph) {
    auto graph = CapturedGraph::capture(context, resources, write);
    CHECK(current() == original);
    auto replay = graph.launch_async(context);
    graph.release_async(queue).wait();
    CHECK(replay.query());
    verify(5);
  }
#endif
  std::printf("Ascend context PASS (%d submissions)\n", runs);
}
}  // namespace

int main() {
  constexpr auto type = Device::Type::kAscend;
  set_runtime_device_type(type);
  int count = 0;
  OK(r::GetDeviceCount(&count));
  if (!count) {
    std::puts("Ascend context skipped (no device)");
    return 0;
  }
  OK(r::SetDevice(0));
  const auto primary = current();
  aclrtContext custom = nullptr;
  OK(aclrtCreateContext(&custom, 0));
  CHECK(custom && custom != primary);
  for (auto target : {primary, custom}) {
    OK(aclrtSetCurrentContext(target));
    ExecutionContext context{Device(type, 0), nullptr, 1};
    OK(r::StreamCreate(&context.stream));
    exercise(context, target == primary ? custom : primary);
    CHECK(current() == target);
    OK(r::StreamDestroy(context.stream));
  }
  OK(aclrtSetCurrentContext(primary));
  OK(aclrtDestroyContext(custom));
}

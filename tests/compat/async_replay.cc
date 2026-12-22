#include <infini/rt/execution.h>

#include <chrono>
#include <cstdio>
#include <thread>
#include <utility>
#include <vector>
using namespace infini::rt;
using namespace std::chrono_literals;
namespace r = infini::rt::runtime;
#define CHECK(expr)                               \
  do {                                            \
    if (!(expr)) throw std::runtime_error(#expr); \
  } while (0)
// Exercise a real replay and verify every byte outside any timing section.
int main() {
  auto type = r::generated_detail::kDefaultDeviceType;
  set_runtime_device_type(type);
  int count = 0;
  CHECK(r::GetDeviceCount(&count) == r::kSuccess && count > 0);
  CHECK(r::SetDevice(0) == r::kSuccess);
  const int peer = count > 1 ? 1 : 0;
  ExecutionContext ctx{Device(type, 0), nullptr, 1};
  CHECK(capabilities(ctx.device).graph);
  CHECK(r::StreamCreate(&ctx.stream) == r::kSuccess);
  int pending = 0;
  {
    CompletionQueue q(ctx);
    constexpr size_t n = 1 << 20;
    auto a = ctx.workspace(n), b = ctx.workspace(n);
    auto* src = const_cast<void*>(a.data());
    auto* dst = const_cast<void*>(b.data());
    std::vector<unsigned char> v(n);
    Resources batch;
    batch.hold(a);
    batch.hold(b);
    auto token = std::make_shared<int>(1);
    std::weak_ptr<int> alive = token;
    batch.hold(std::move(token));
    auto g = CapturedGraph::capture(ctx, std::move(batch), [&] {
      for (int j = 0; j < 16; j++)
        CHECK(r::MemcpyAsync(dst, src, n, r::kMemcpyDeviceToDevice,
                             ctx.stream) == r::kSuccess);
    });
    for (int round = 1; round <= 64; round++) {
      Resources input_owner;
      input_owner.hold(a);
      auto input = q.submit_async(std::move(input_owner), [&] {
        CHECK(r::MemsetAsync(src, round, n, ctx.stream) == r::kSuccess);
      });
      auto out = g.launch_async(ctx);
      auto last = g.last_completion();
      if (!out.wait_for(0ns)) pending++;
      if (round == 64) {
        auto retired = g.release_async(q);
        std::thread t([retired, type, peer] {
          set_runtime_device_type(type);
          CHECK(r::SetDevice(peer) == r::kSuccess);
          retired.wait();
          int device = -1;
          CHECK(r::GetDevice(&device) == r::kSuccess && device == peer);
        });
        t.join();
        CHECK(alive.expired());
      } else
        CHECK(!alive.expired());
      CHECK(last.wait_for(2s) && out.query() && input.query());
      CHECK(r::Memcpy(v.data(), dst, n, r::kMemcpyDeviceToHost) == r::kSuccess);
      for (auto c : v) CHECK(c == round);
    }
    q.drain();
  }
  CHECK(r::StreamDestroy(ctx.stream) == r::kSuccess);
  printf(
      "PASS graphs=1 launches=64 changing_inputs=64 bytes_verified=67108864 "
      "zero_timeout_pending=%d restored_device=%d owner_expired=1\n",
      pending, peer);
}

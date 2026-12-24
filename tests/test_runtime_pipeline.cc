#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/memory_manager.h>

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
using namespace std::chrono_literals;

void check(r::Error result) {
  if (result != r::kSuccess)
    throw std::runtime_error("pipeline runtime error " +
                             std::to_string(result));
}

void pipeline(Device d, MemoryManager& pool, r::Stream a, r::Stream b,
              r::Stream c, bool replay) {
  constexpr size_t rounds = 32, bytes = 32768;
  auto first = pool.bind("producer", a);
  auto second = pool.bind("transform", b);
  auto third = pool.bind("consumer", c);
  ExecutionContext producer{d, a, 1, &first}, transform{d, b, 2, &second},
      consumer{d, c, 3, &third};
  CompletionQueue output(consumer);
  auto patterns = producer.workspace(bytes * rounds);
  auto src = producer.workspace(bytes);
  auto dst = transform.workspace(bytes);
  auto snapshots = consumer.workspace(bytes * rounds);
  auto address = [](const Storage& x) {
    return static_cast<unsigned char*>(const_cast<void*>(x.data()));
  };
  std::vector<unsigned char> data(bytes * rounds), result(data.size());
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = static_cast<unsigned char>(i / bytes * 37 + i * 13 + replay);
  check(r::Memcpy(address(patterns), data.data(), data.size(),
                  r::kMemcpyHostToDevice));
  // Use a fresh event per edge to avoid assumptions about SDK re-recording.
  std::array<r::Event, rounds * 3> edges{};
  for (auto& e : edges) check(r::EventCreate(&e));
  check(r::DeviceSynchronize());
  auto copy = [&] {
    check(r::MemcpyAsync(address(dst), src.data(), bytes,
                         r::kMemcpyDeviceToDevice, b));
  };
  auto submit = [&](auto run) {
    for (size_t i = 0; i < rounds; ++i) {
      // Never overwrite the previous input or output before its last reader.
      if (i) producer.wait(d, edges[3 * i - 1]);
      check(r::MemcpyAsync(address(src), address(patterns) + i * bytes, bytes,
                           r::kMemcpyDeviceToDevice, a));
      check(r::EventRecord(edges[3 * i], a));
      transform.wait(d, edges[3 * i]);
      run();
      check(r::EventRecord(edges[3 * i + 1], b));
      consumer.wait(d, edges[3 * i + 1]);
      check(r::MemcpyAsync(address(snapshots) + i * bytes, dst.data(), bytes,
                           r::kMemcpyDeviceToDevice, c));
      check(r::EventRecord(edges[3 * i + 2], c));
    }
    Resources held;
    held.hold(snapshots);
    auto done = output.submit_async(std::move(held), [] {});
    if (!done.wait_for(10s)) throw std::runtime_error("consumer stalled");
    output.drain();
  };
  if (!replay) {
    submit(copy);
  } else {
#ifdef INFINI_RT_HAS_GRAPH_API
    CompletionQueue queue(transform);
    std::weak_ptr<int> token;
    Resources inputs;
    inputs.hold(src);
    inputs.hold(dst);
    {
      auto owner = std::make_shared<int>(42);
      token = owner;
      inputs.hold(owner);
    }
    auto graph = CapturedGraph::capture(transform, std::move(inputs), copy);
    auto reject = [&](ExecutionContext ctx) {
      try {
        graph.launch(ctx);
      } catch (const std::logic_error&) {
        return;
      }
      throw std::runtime_error("invalid graph launch accepted");
    };
    auto stale = transform;
    ++stale.generation;
    reject(stale);
    submit([&] { graph.launch(transform); });
    if (token.expired()) throw std::runtime_error("early graph release");
    auto retired = graph.release_async(queue);
    reject(transform);
    if (!retired.wait_for(10s))
      throw std::runtime_error("graph retirement stalled");
    queue.drain();
    if (!token.expired()) throw std::runtime_error("graph resources retained");
#else
    throw std::runtime_error("graph capability without graph API");
#endif
  }
  check(r::Memcpy(result.data(), snapshots.data(), result.size(),
                  r::kMemcpyDeviceToHost));
  if (result != data) throw std::runtime_error("incorrect pipeline snapshots");
  for (auto e : edges) check(r::EventDestroy(e));
  std::printf("PIPELINE mode=%s streams=3 rounds=%zu verified_bytes=%zu\n",
              replay ? "graph" : "eager", rounds, data.size());
}
}  // namespace

int main() {
  Device d(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(d.type())) return status;
  DeviceGuard guard(d.type(), d.index(), true);
  const auto cap = capabilities(d);
  std::printf(
      "CAPS events=%d graph=%d task_update=%d async_alloc=%d priority=%d\n",
      cap.events, cap.graph, cap.graph_task_update, cap.async_allocation,
      cap.stream_priority);
  if (!cap.events || !cap.device_available) return 1;
  std::array<r::Stream, 3> streams{};
  for (auto& s : streams) check(r::StreamCreate(&s));
  {
    MemoryManager pool(d, {MemoryPoolPolicy::Arena, 8 << 20});
    for (bool replay : {false, true}) {
      if (replay && !cap.graph) continue;
      pipeline(d, pool, streams[0], streams[1], streams[2], replay);
      if (pool.stats().active_allocations)
        throw std::runtime_error("pipeline lease leak");
    }
    for (auto s : streams) pool.retire_stream(s);
  }
  for (auto s : streams) check(r::StreamDestroy(s));
}

#include <infini/rt/execution.h>

#include <stdexcept>
#include <utility>
#include <vector>

#include "../src/stream_dependency.h"

// CPU-only executable. Forward to real timestamp events, counting generic
// calls at the same boundary for internal edges and public external waits.
namespace infini::rt::runtime {
namespace {
using Host = Runtime<Device::Type::kCpu>;
struct Trace {
  int records = 0, queries = 0, syncs = 0, closes = 0;
  bool fail_record = false, fail_wait = false;
  Stream source{};
  Event recorded{};
  std::vector<std::pair<Stream, Stream>> edges;
};
Trace trace;
constexpr Error record_error = 71, wait_error = 72;
}  // namespace

Error EventRecord(Event event, Stream stream) {
  ++trace.records;
  if (std::exchange(trace.fail_record, false)) return record_error;
  trace.source = stream;
  trace.recorded = event;
  return Host::EventRecord(event, stream);
}

Error StreamWaitEvent(Stream target, Event event, unsigned flags) {
  if (!event || event != trace.recorded || flags)
    throw std::logic_error("unexpected event or wait flags");
  trace.edges.emplace_back(trace.source, target);
  if (std::exchange(trace.fail_wait, false)) return wait_error;
  return Host::StreamWaitEvent(target, event, flags);
}

Error EventQuery(Event event) {
  ++trace.queries;
  return Host::EventQuery(event);
}

Error EventSynchronize(Event event) {
  ++trace.syncs;
  return Host::EventSynchronize(event);
}

Error EventDestroy(Event event) {
  ++trace.closes;
  if (trace.recorded == event) trace.recorded = nullptr;
  return Host::EventDestroy(event);
}
}  // namespace infini::rt::runtime

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void expect_error(r::Error expected, F operation) {
  try {
    operation();
  } catch (const detail::NativeError& e) {
    if (e.status == expected) return;
    throw;
  }
  throw std::runtime_error("lost dependency error");
}

void external_waits() {
  auto& t = r::trace;
  t = {};
  const Device cpu{};
  auto ctx = ExecutionContext::on(cpu, nullptr);
  auto rebound = ExecutionContext::on(cpu, nullptr);
  CompletionQueue queue(ctx);
  auto done = queue.submit_async({}, [] {});
  auto copy = done;
  for (int i = 0; i < 32; ++i) {
    ctx.wait(done);
    rebound.wait(copy);
    check(copy.query(), "CPU submission pending");
  }
  queue.drain();
  check(!t.records && t.edges.empty() && !t.queries && !t.syncs && !t.closes,
        "inline completion submitted native work");

  // The same raw handle may be recorded again. Even without a new record
  // the next native call can report an error from earlier work.
  detail::EventOps ops;
  auto event = ops.create();
  for (int i = 0; i < 2; ++i) {
    ops.record(event, nullptr);
    ctx.wait(cpu, event);
    t.fail_wait = true;
    expect_error(r::wait_error, [&] { ctx.wait(cpu, event); });
    ctx.wait(cpu, event);
    rebound.wait(cpu, event);
    check(ops.ready(event), "external timestamp not ready");
  }
  ops.destroy(event);
  check(t.records == 2 && t.edges.size() == 8 && t.queries == 2 &&
            !t.syncs && t.closes == 1,
        "external wait elided or converted to host synchronization");
}

void reader_epochs() {
  auto& t = r::trace;
  t = {};
  // Opaque identities for the dependency helper only. No device streams.
  int ids[3]{};
  r::Stream a = &ids[0], b = &ids[1], c = &ids[2];
  detail::StreamDependencies deps;
  std::vector<r::Stream> readers;
  auto validate = [](r::Stream) {};
  auto read = [&](r::Stream target) {
    deps.read(target, a, readers, false, validate);
  };
  read(a);
  deps.join(a, a, readers, false, validate);
  check(t.edges.empty() && !t.records && readers.empty(), "self edge");

  t.fail_record = true;
  expect_error(r::record_error, [&] { read(b); });
  check(readers.empty() && t.edges.empty() && t.closes == 1,
        "failed record was observed");
  t.fail_wait = true;
  expect_error(r::wait_error, [&] { read(b); });
  check(readers.empty() && t.closes == 2, "failed reader published");
  read(b);
  read(c);
  for (int i = 0; i < 32; ++i) read(b);
  check(readers == std::vector<r::Stream>{b, c} && t.records == 4,
        "duplicate reader recorded");

  // Reacquiring the primary still joins every other reader. The caller
  // starts a new epoch only after the complete join succeeds.
  deps.join(a, a, readers, false, validate);
  readers.clear();
  read(b);
  decltype(t.edges) expected{{a, b}, {a, b}, {a, c}, {b, a}, {c, a}, {a, b}};
  check(t.edges == expected && t.records == 7 && t.closes == 7 &&
            !t.queries && !t.syncs,
        "lost or repeated reader dependency across epochs");
}
}  // namespace

int main() {
  external_waits();
  reader_epochs();
}

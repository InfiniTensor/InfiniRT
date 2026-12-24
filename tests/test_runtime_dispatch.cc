#include <infini/rt.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../src/completion_queue.h"
#include "device_probe.h"
#include "test_helper.h"

namespace {

namespace runtime = infini::rt::runtime;

struct RuntimeApiExpectations {
  bool async_memcpy;
  bool host_memory;
  std::optional<bool> async_memory;  // Unset for device-dependent pools.
  bool mem_get_info;
  bool memset_async;
  bool stream_wait_event;
  bool event;
  bool event_elapsed_time;
};

void ExpectSuccess(infini::rt::test::TestContext* context,
                   runtime::Error status, std::string_view message) {
  context->Expect(status == runtime::kSuccess, message);
}

void ExpectFailure(infini::rt::test::TestContext* context,
                   runtime::Error status, std::string_view message) {
  context->Expect(status != runtime::kSuccess, message);
}

void ExpectStatus(infini::rt::test::TestContext* context, runtime::Error status,
                  bool expect_success, std::string_view message) {
  if (expect_success) {
    ExpectSuccess(context, status, message);
  } else {
    ExpectFailure(context, status, message);
  }
}

std::string Message(std::string_view backend_name, std::string_view message) {
  return std::string{backend_name} + " dispatch should " +
         std::string{message} + ".";
}

bool skipped_device = false;

bool SelectDevice(infini::rt::test::TestContext* context,
                  infini::rt::Device::Type device_type,
                  const char* backend_name) {
  infini::rt::set_runtime_device_type(device_type);
  if (!context->Expect(infini::rt::runtime_device_type() == device_type,
                       Message(backend_name, "report the selected backend"))) {
    return false;
  }

  if (int result = infini::rt::test::ProbeDevices(device_type)) {
    if (result == 77)
      skipped_device = true;
    else
      context->Expect(false, Message(backend_name, "enumerate devices"));
    return false;
  }
  return context->Expect(runtime::SetDevice(0) == runtime::kSuccess,
                         Message(backend_name, "select device 0"));
}

bool CreateStream(infini::rt::test::TestContext* context,
                  const char* backend_name, runtime::Stream* stream) {
  const auto status = runtime::StreamCreate(stream);
  ExpectSuccess(context, status, Message(backend_name, "create a stream"));
  return status == runtime::kSuccess;
}

void DestroyStream(infini::rt::test::TestContext* context,
                   const char* backend_name, runtime::Stream stream) {
  ExpectSuccess(context, runtime::StreamDestroy(stream),
                Message(backend_name, "destroy a stream"));
}

void TestCoreDispatch(infini::rt::test::TestContext* context,
                      const char* backend_name,
                      const RuntimeApiExpectations& expectations) {
  std::array<std::uint8_t, 4> input{1, 2, 3, 4};
  std::array<std::uint8_t, 4> output{};
  void* ptr = nullptr;

  int current_device = -1;
  ExpectSuccess(context, runtime::GetDevice(&current_device),
                Message(backend_name, "get the current device"));
  context->ExpectEqual(current_device, 0,
                       Message(backend_name, "keep the current device"));

  float* typed = nullptr;
  ExpectSuccess(context, runtime::Malloc(&typed, 4 * sizeof(float)),
                Message(backend_name, "allocate through a typed pointer"));
  context->Expect(typed != nullptr, "typed allocation must return a pointer");
  ExpectSuccess(context, runtime::Free(typed),
                Message(backend_name, "free typed memory"));
  float** missing = nullptr;
  context->Expect(runtime::Malloc(missing, 1) != runtime::kSuccess,
                  "null typed output must be rejected");
  ExpectSuccess(context, runtime::Malloc(&ptr, input.size()),
                Message(backend_name, "allocate memory"));
  if (ptr == nullptr) {
    return;
  }

  ExpectSuccess(context,
                runtime::Memcpy(ptr, input.data(), input.size(),
                                runtime::kMemcpyHostToDevice),
                Message(backend_name, "copy host data to runtime memory"));

  runtime::Stream stream{};
  const auto async_status = runtime::MemcpyAsync(
      ptr, input.data(), input.size(), runtime::kMemcpyHostToDevice, stream);
  ExpectStatus(context, async_status, expectations.async_memcpy,
               Message(backend_name, "report expected async memcpy support"));
  if (expectations.async_memcpy) {
    ExpectSuccess(context, runtime::DeviceSynchronize(),
                  Message(backend_name, "synchronize async copy"));
  }

  ExpectSuccess(context,
                runtime::Memcpy(output.data(), ptr, output.size(),
                                runtime::kMemcpyDeviceToHost),
                Message(backend_name, "copy runtime memory to host"));

  context->ExpectEqual(output, input,
                       Message(backend_name, "preserve copied bytes"));

  ExpectSuccess(context, runtime::Memset(ptr, 0x5A, output.size()),
                Message(backend_name, "fill runtime memory"));
  ExpectSuccess(context, runtime::DeviceSynchronize(),
                Message(backend_name, "synchronize filled memory"));
  ExpectSuccess(context,
                runtime::Memcpy(output.data(), ptr, output.size(),
                                runtime::kMemcpyDeviceToHost),
                Message(backend_name, "copy filled memory to host"));
  for (const auto value : output) {
    context->ExpectEqual(value, static_cast<std::uint8_t>(0x5A),
                         Message(backend_name, "preserve filled bytes"));
  }

  ExpectSuccess(context, runtime::Free(ptr),
                Message(backend_name, "free memory"));
}

void TestHostMemory(infini::rt::test::TestContext* context,
                    const char* backend_name,
                    const RuntimeApiExpectations& expectations) {
  void* ptr = nullptr;
  const auto malloc_status = runtime::MallocHost(&ptr, 16);
  ExpectStatus(context, malloc_status, expectations.host_memory,
               Message(backend_name, "report expected host memory support"));

  if (expectations.host_memory) {
    context->Expect(
        ptr != nullptr,
        Message(backend_name, "produce a pointer from host allocation"));
    if (ptr != nullptr) {
      ExpectSuccess(context, runtime::FreeHost(ptr),
                    Message(backend_name, "free host memory"));
    }
  }
}

void TestAsyncMemory(infini::rt::test::TestContext* context,
                     const char* backend_name, bool supported) {
  runtime::Stream stream{};
  if (!CreateStream(context, backend_name, &stream)) {
    return;
  }

  std::uint32_t* ptr = nullptr;
  const auto malloc_status = runtime::MallocAsync(&ptr, 16, stream);
  ExpectStatus(
      context, malloc_status, supported,
      Message(backend_name, "report expected async allocation support"));

  if (supported) {
    context->Expect(
        ptr != nullptr,
        Message(backend_name, "produce a pointer from async allocation"));
    if (ptr != nullptr) {
      ExpectSuccess(context, runtime::FreeAsync(ptr, stream),
                    Message(backend_name, "free async memory"));
      ExpectSuccess(
          context, runtime::StreamSynchronize(stream),
          Message(backend_name, "synchronize async memory operations"));
    }
  } else if (ptr != nullptr) {
    context->Expect(false, "Unsupported async allocation returned a pointer.");
    ExpectSuccess(context, runtime::Free(ptr),
                  Message(backend_name, "free unexpected async allocation"));
  }

  DestroyStream(context, backend_name, stream);
}

void TestMemGetInfo(infini::rt::test::TestContext* context,
                    const char* backend_name,
                    const RuntimeApiExpectations& expectations) {
  std::size_t free = 0;
  std::size_t total = 0;
  const auto status = runtime::MemGetInfo(&free, &total);
  ExpectStatus(context, status, expectations.mem_get_info,
               Message(backend_name, "report expected memory info support"));

  if (expectations.mem_get_info) {
    context->Expect(total > 0, Message(backend_name, "report total memory"));
    context->Expect(
        free <= total,
        Message(backend_name, "report free memory not exceeding total memory"));
  }
}

void TestMemsetAsync(infini::rt::test::TestContext* context,
                     const char* backend_name,
                     const RuntimeApiExpectations& expectations) {
  std::array<std::uint8_t, 4> output{};
  void* ptr = nullptr;

  ExpectSuccess(context, runtime::Malloc(&ptr, output.size()),
                Message(backend_name, "allocate async memset memory"));
  if (ptr == nullptr) {
    return;
  }

  runtime::Stream stream{};
  if (!CreateStream(context, backend_name, &stream)) {
    ExpectSuccess(context, runtime::Free(ptr),
                  Message(backend_name, "free async memset memory"));
    return;
  }

  const auto memset_status =
      runtime::MemsetAsync(ptr, 0xA5, output.size(), stream);
  ExpectStatus(context, memset_status, expectations.memset_async,
               Message(backend_name, "report expected async memset support"));

  if (expectations.memset_async) {
    ExpectSuccess(context, runtime::StreamSynchronize(stream),
                  Message(backend_name, "synchronize async memset"));
    ExpectSuccess(context,
                  runtime::Memcpy(output.data(), ptr, output.size(),
                                  runtime::kMemcpyDeviceToHost),
                  Message(backend_name, "copy async filled memory to host"));
    for (const auto value : output) {
      context->ExpectEqual(
          value, static_cast<std::uint8_t>(0xA5),
          Message(backend_name, "preserve async filled bytes"));
    }
  }

  DestroyStream(context, backend_name, stream);
  ExpectSuccess(context, runtime::Free(ptr),
                Message(backend_name, "free async memset memory"));
}

void TestStream(infini::rt::test::TestContext* context,
                const char* backend_name) {
  runtime::Stream stream{};
  if (!CreateStream(context, backend_name, &stream)) {
    return;
  }

  ExpectSuccess(context, runtime::StreamSynchronize(stream),
                Message(backend_name, "synchronize a stream"));
  DestroyStream(context, backend_name, stream);
}

void TestEvent(infini::rt::test::TestContext* context, const char* backend_name,
               const RuntimeApiExpectations& expectations) {
  runtime::Event event{};
  const auto create_status = runtime::EventCreate(&event);
  ExpectStatus(context, create_status, expectations.event,
               Message(backend_name, "report expected event support"));

  if (!expectations.event) {
    return;
  }

  context->Expect(
      event != nullptr,
      Message(backend_name, "produce an event from event creation"));
  if (event == nullptr) {
    return;
  }

  ExpectSuccess(context, runtime::EventRecord(event, runtime::Stream{}),
                Message(backend_name, "record an event"));
  ExpectSuccess(context, runtime::EventSynchronize(event),
                Message(backend_name, "synchronize an event"));
  ExpectSuccess(context, runtime::EventQuery(event),
                Message(backend_name, "query a completed event"));
  ExpectSuccess(context, runtime::EventDestroy(event),
                Message(backend_name, "destroy an event"));

  runtime::Event flagged_event{};
  ExpectSuccess(context, runtime::EventCreateWithFlags(&flagged_event, 0),
                Message(backend_name, "create an event with flags"));
  if (flagged_event != nullptr) {
    ExpectSuccess(context, runtime::EventDestroy(flagged_event),
                  Message(backend_name, "destroy a flagged event"));
  }
}

void TestStreamWaitEvent(infini::rt::test::TestContext* context,
                         const char* backend_name,
                         const RuntimeApiExpectations& expectations) {
  runtime::Stream stream{};
  if (!CreateStream(context, backend_name, &stream)) {
    return;
  }

  runtime::Event event{};
  if (expectations.event) {
    ExpectSuccess(context, runtime::EventCreate(&event),
                  Message(backend_name, "create a stream wait event"));
    if (event != nullptr) {
      ExpectSuccess(context, runtime::EventRecord(event, stream),
                    Message(backend_name, "record a stream wait event"));
    }
  }

  const auto wait_status = runtime::StreamWaitEvent(stream, event, 0);
  ExpectStatus(
      context, wait_status, expectations.stream_wait_event,
      Message(backend_name, "report expected stream wait event support"));
  ExpectSuccess(context, runtime::StreamSynchronize(stream),
                Message(backend_name, "synchronize after stream wait event"));

  if (event != nullptr) {
    ExpectSuccess(context, runtime::EventDestroy(event),
                  Message(backend_name, "destroy a stream wait event"));
  }
  DestroyStream(context, backend_name, stream);
}

void TestEventElapsedTime(infini::rt::test::TestContext* context,
                          const char* backend_name,
                          const RuntimeApiExpectations& expectations) {
  runtime::Event start{};
  runtime::Event end{};
  if (expectations.event) {
    ExpectSuccess(context, runtime::EventCreate(&start),
                  Message(backend_name, "create an elapsed-time start event"));
    ExpectSuccess(context, runtime::EventCreate(&end),
                  Message(backend_name, "create an elapsed-time end event"));
  }

  if (expectations.event_elapsed_time) {
    ExpectSuccess(context, runtime::EventRecord(start, runtime::Stream{}),
                  Message(backend_name, "record an elapsed-time start event"));
    ExpectSuccess(context, runtime::EventRecord(end, runtime::Stream{}),
                  Message(backend_name, "record an elapsed-time end event"));
    ExpectSuccess(context, runtime::EventSynchronize(end),
                  Message(backend_name, "synchronize an elapsed-time event"));
  }

  float elapsed_ms = 0.0f;
  const auto elapsed_status =
      runtime::EventElapsedTime(&elapsed_ms, start, end);
  ExpectStatus(
      context, elapsed_status, expectations.event_elapsed_time,
      Message(backend_name, "report expected event elapsed-time support"));

  if (start != nullptr) {
    ExpectSuccess(context, runtime::EventDestroy(start),
                  Message(backend_name, "destroy an elapsed-time start event"));
  }
  if (end != nullptr) {
    ExpectSuccess(context, runtime::EventDestroy(end),
                  Message(backend_name, "destroy an elapsed-time end event"));
  }
}

struct FakeEvents {
  std::array<bool, 3> ready{};
  std::map<int, int> stream;
  int next = 1;
  bool fail = false;
};

struct FakeOps {
  FakeEvents* events;

  int create() { return events->next++; }
  void record(int event, int stream) {
    if (events->fail) throw std::runtime_error("injected record failure");
    events->stream[event] = stream;
  }
  bool ready(int event) { return events->ready.at(events->stream.at(event)); }
  void wait(int event) {
    if (!ready(event)) throw std::runtime_error("injected wait failure");
  }
  void destroy(int event) { events->stream.erase(event); }
};

void TestCompletion(infini::rt::test::TestContext& test) {
  FakeEvents events;
  infini::rt::detail::CompletionQueue<int, int, std::shared_ptr<int>, FakeOps>
      queue(FakeOps{&events});
  auto allocation = std::make_shared<int>(42);
  std::weak_ptr<int> owner = allocation;
  queue.retire(1, allocation);
  queue.retire(2, allocation);
  allocation.reset();
  auto independent = std::make_shared<int>(9);
  std::weak_ptr<int> independent_owner = independent;
  queue.retire(2, independent);
  independent.reset();
  events.ready[2] = true;
  queue.collect(false, true);
  test.Expect(!owner.expired(), "The delayed stream must retain the block.");
  test.Expect(independent_owner.expired(),
              "A delayed stream must not stall an independent stream.");
  events.ready[1] = true;
  queue.collect(false, true);
  test.Expect(owner.expired(), "Both completions must release the block.");
  queue.collect(true);

  allocation = std::make_shared<int>(7);
  owner = allocation;
  queue.retire(1, allocation);
  allocation.reset();
  events.fail = true;
  bool reported = false;
  try {
    queue.collect(true);
  } catch (const std::runtime_error&) {
    reported = true;
  }
  test.Expect(reported && !owner.expired(),
              "A failed checkpoint must retain the block and report failure.");
  events.fail = false;
  queue.collect(true);
  test.Expect(owner.expired() && queue.drained(),
              "Retry must release the block.");
}

void TestPool(infini::rt::test::TestContext* context,
              infini::rt::Device::Type type, const char* backend_name) {
  runtime::Stream producer{}, consumer{};
  if (!CreateStream(context, backend_name, &producer)) return;
  if (!CreateStream(context, backend_name, &consumer)) {
    DestroyStream(context, backend_name, producer);
    return;
  }
  runtime::Event ready{};
  auto expect = [&](runtime::Error status, std::string_view operation) {
    ExpectSuccess(context, status, Message(backend_name, operation));
  };
  try {
    infini::rt::MultiStreamMemoryPool pool(
        {type, 0}, {infini::rt::MemoryPoolPolicy::OnDemand});
    constexpr std::size_t bytes = 256;
    auto* input = pool.allocate(bytes, producer);
    if (type == infini::rt::Device::Type::kCpu) {
      pool.release(input);
      auto* next = pool.allocate(bytes, producer);
      context->Expect(next == input, "CPU reuse should be immediate.");
      pool.release(next);
      pool.trim();
      return;  // CPU streams are null and require no destruction.
    }
    auto* output = pool.allocate(bytes, consumer);
    pool.record_use(input, consumer);
    expect(runtime::EventCreate(&ready), "create a producer event");
    expect(runtime::MemsetAsync(input, 0x5a, bytes, producer),
           "write on producer");
    expect(runtime::EventRecord(ready, producer), "record producer completion");
    expect(runtime::StreamWaitEvent(consumer, ready, 0), "wait on consumer");
    expect(runtime::MemcpyAsync(output, input, bytes,
                                runtime::kMemcpyDeviceToDevice, consumer),
           "copy on consumer");
    pool.release(input);
    auto* next = pool.allocate(bytes, producer);
    // A GPU retirement may already have completed. Overwrite the new block
    // so the readback below catches reuse before the consumer copy.
    expect(runtime::MemsetAsync(next, 0, bytes, producer), "write next block");
    pool.release(next);
    pool.trim();
    std::array<unsigned char, bytes> result{}, expected{};
    expected.fill(0x5a);
    expect(runtime::Memcpy(result.data(), output, bytes,
                           runtime::kMemcpyDeviceToHost),
           "read back consumer data");
    context->Expect(result == expected,
                    "The consumer must read the original data.");
    pool.release(output);

    // A reuse hit must join the previous pool-stream write, including
    // backends that use synchronous backing allocations.
    infini::rt::StreamMemoryPool cached({type, 0});
    auto* first = cached.allocate(bytes);
    for (int i = 0; i < 32; ++i)
      expect(runtime::MemsetAsync(first, i, bytes, cached.stream()),
             "queue pool write");
    cached.deallocate(first);
    auto* second = cached.allocate_on_stream(bytes, consumer);
    context->Expect(second == first, "Expected a pool cache hit.");
    auto* copy = pool.allocate(bytes, consumer);
    expect(runtime::MemcpyAsync(copy, second, bytes,
                                runtime::kMemcpyDeviceToDevice, consumer),
           "read on another stream");
    expect(runtime::StreamSynchronize(consumer), "finish consumer");
    expect(runtime::Memcpy(result.data(), copy, bytes,
                           runtime::kMemcpyDeviceToHost),
           "check cache reuse");
    expected.fill(31);
    context->Expect(result == expected,
                    "Reused memory must observe pool writes.");
    cached.deallocate(second);
    pool.release(copy);
    pool.trim();
  } catch (const std::exception& error) {
    context->Expect(false, error.what());
  }
  if (ready) expect(runtime::EventDestroy(ready), "destroy producer event");
  DestroyStream(context, backend_name, consumer);
  DestroyStream(context, backend_name, producer);
}

void TestDispatch(infini::rt::test::TestContext* context,
                  infini::rt::Device::Type device_type,
                  const char* backend_name,
                  const RuntimeApiExpectations& expectations) {
  if (!SelectDevice(context, device_type, backend_name)) {
    return;
  }

  const auto caps = infini::rt::capabilities({device_type, 0});
  if (!context->Expect(caps.status == runtime::kSuccess,
                       Message(backend_name, "probe device capabilities")))
    return;
  const auto features = runtime::GetExtensionCapabilities();
  context->Expect(caps.device_available && caps.events == expectations.event &&
                      caps.memory_info == expectations.mem_get_info &&
                      caps.async_allocation == features.async_allocation &&
                      caps.stream_priority == features.stream_priority &&
                      features.host_allocation == expectations.host_memory,
                  Message(backend_name, "agree on device capabilities"));
  if (device_type == infini::rt::Device::Type::kCpu) {
    context->Expect(
        !caps.graph && !features.capture_query && !features.event_create_flags,
        "CPU has synchronous events and no graph support.");
    TestPool(context, device_type, backend_name);
  } else if (device_type != infini::rt::Device::Type::kKunlun) {
    context->Expect(features.event_create_flags,
                    Message(backend_name, "expose native event flags"));
    if (!features.capture_query) {
      runtime::CaptureState state{};
      context->Expect(runtime::StreamGetCaptureState(nullptr, &state) !=
                              runtime::kSuccess &&
                          state == runtime::CaptureState::Unknown,
                      "Missing capture queries must fail closed.");
    }
  }
  TestCoreDispatch(context, backend_name, expectations);
  TestHostMemory(context, backend_name, expectations);
  TestAsyncMemory(
      context, backend_name,
      device_type != infini::rt::Device::Type::kCpu ||
          expectations.async_memory.value_or(caps.async_allocation));
  TestMemGetInfo(context, backend_name, expectations);
  TestMemsetAsync(context, backend_name, expectations);
  TestStream(context, backend_name);
  TestEvent(context, backend_name, expectations);
  TestStreamWaitEvent(context, backend_name, expectations);
  TestEventElapsedTime(context, backend_name, expectations);
  if (expectations.event && expectations.stream_wait_event &&
      expectations.memset_async && expectations.async_memcpy)
    TestPool(context, device_type, backend_name);
}

}  // namespace

int main() {
  infini::rt::test::TestContext context;
  TestCompletion(context);

#if defined(INFINI_RT_TEST_WITH_CPU)
#ifndef __linux__
  constexpr bool cpu_memory_info = false;
#else
  constexpr bool cpu_memory_info = true;
#endif
  TestDispatch(&context, infini::rt::Device::Type::kCpu, "CPU",
               {false, true, false, cpu_memory_info, false, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_NVIDIA)
  TestDispatch(&context, infini::rt::Device::Type::kNvidia, "NVIDIA",
               {true, true, true, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_ILUVATAR)
  TestDispatch(&context, infini::rt::Device::Type::kIluvatar, "ILUVATAR",
               {true, true, true, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_HYGON)
  TestDispatch(&context, infini::rt::Device::Type::kHygon, "HYGON",
               {true, true, std::nullopt, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_THEAD)
  TestDispatch(&context, infini::rt::Device::Type::kThead, "THEAD",
               {true, true, true, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_METAX)
  TestDispatch(&context, infini::rt::Device::Type::kMetax, "METAX",
               {true, true, std::nullopt, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_MARS)
  TestDispatch(&context, infini::rt::Device::Type::kMars, "MARS",
               {true, true, true, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_MOORE)
  TestDispatch(&context, infini::rt::Device::Type::kMoore, "MOORE",
               {true, true, false, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_CAMBRICON)
  TestDispatch(&context, infini::rt::Device::Type::kCambricon, "CAMBRICON",
               {true, true, std::nullopt, true, true, true, true, true});
#endif

#if defined(INFINI_RT_TEST_WITH_ASCEND)
  TestDispatch(&context, infini::rt::Device::Type::kAscend, "ASCEND",
               {true, true, false, true, true, true, true, true});
#endif

  if (!context.ExitCode() && skipped_device) return 77;
  return context.ExitCode();
}

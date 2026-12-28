#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "test_helper.h"

namespace infini::rt::test {
// Native and dispatched calls use independent types and expected capabilities.
// Only the sequence and its assertions are shared.
template <class Api>
struct RuntimeCases {
  using Stream = typename Api::Stream;
  using Event = typename Api::Event;
  TestContext& test;
  const char* backend;

  bool check(bool ok, const char* action) const {
    return ok ||
           test.Expect(false, std::string(backend) + " failed to " + action);
  }
  bool status(typename Api::Error result, const char* action,
              bool expected = true) const {
    return check((result == Api::kSuccess) == expected, action);
  }
  template <class F>
  void with_stream(F body) const {
    Stream s{};
    if (!status(Api::StreamCreate(&s), "create stream")) return;
    body(s);
    status(Api::StreamDestroy(s), "destroy stream");
  }

  void host_memory(bool supported) const {
    void* p = nullptr;
    status(Api::MallocHost(&p, 16), "report host allocation support",
           supported);
    if (supported && check(p != nullptr, "allocate host memory"))
      status(Api::FreeHost(p), "free host memory");
  }

  template <class T = void>
  void async_memory(bool supported) const {
    with_stream([&](Stream s) {
      T* p = nullptr;
      status(Api::MallocAsync(&p, 16, s), "report async allocation support",
             supported);
      if (supported && check(p != nullptr, "allocate async memory")) {
        status(Api::FreeAsync(p, s), "free async memory");
        status(Api::StreamSynchronize(s), "synchronize async free");
      } else if (p) {
        check(false, "reject unsupported async allocation");
        status(Api::Free(p), "free unexpected allocation");
      }
    });
  }
  void memory_info(bool supported) const {
    std::size_t free = 0, total = 0;
    status(Api::MemGetInfo(&free, &total), "report memory info support",
           supported);
    if (supported) {
      check(total > 0, "report total memory");
      check(free <= total, "bound free memory by total memory");
    }
  }
  void memset_async(bool supported) const {
    std::array<std::uint8_t, 4> output{};
    void* p = nullptr;
    status(Api::Malloc(&p, output.size()), "allocate memset buffer");
    if (!check(p != nullptr, "return memset buffer")) return;
    with_stream([&](Stream s) {
      status(Api::MemsetAsync(p, 0xA5, output.size(), s),
             "report async memset support", supported);
      if (supported) {
        status(Api::StreamSynchronize(s), "synchronize async memset");
        status(Api::Memcpy(output.data(), p, output.size(),
                           Api::kMemcpyDeviceToHost),
               "read memset buffer");
        for (auto byte : output)
          check(byte == 0xA5, "preserve bytes after async memset");
      }
    });
    status(Api::Free(p), "free memset buffer");
  }
  void stream() const {
    with_stream([&](Stream s) {
      status(Api::StreamSynchronize(s), "synchronize stream");
    });
  }
  void destroy(Event e) const {
    if (e != Event{}) status(Api::EventDestroy(e), "destroy event");
  }
  void event(bool supported) const {
    Event e{};
    status(Api::EventCreate(&e), "report event support", supported);
    if (!supported || !check(e != Event{}, "return event")) return;
    status(Api::EventRecord(e, Stream{}), "record event");
    status(Api::EventSynchronize(e), "synchronize event");
    status(Api::EventQuery(e), "query completed event");
    destroy(e);
    Event flagged{};
    status(Api::EventCreateWithFlags(&flagged, 0), "create flagged event");
    destroy(flagged);
  }
  void wait_event(bool events, bool supported) const {
    with_stream([&](Stream s) {
      Event e{};
      if (events) {
        status(Api::EventCreate(&e), "create wait event");
        if (e != Event{}) status(Api::EventRecord(e, s), "record wait event");
      }
      status(Api::StreamWaitEvent(s, e, 0), "report stream wait support",
             supported);
      status(Api::StreamSynchronize(s), "synchronize after event");
      destroy(e);
    });
  }
  template <class Work>
  float elapsed_time(bool events, bool supported, Work work) const {
    Event start{}, end{};
    if (events) {
      status(Api::EventCreate(&start), "create start event");
      status(Api::EventCreate(&end), "create end event");
    }
    if (supported) {
      status(Api::EventRecord(start, Stream{}), "record start event");
      work();
      status(Api::EventRecord(end, Stream{}), "record end event");
      status(Api::EventSynchronize(end), "synchronize timing event");
    }
    float ms = 0;
    status(Api::EventElapsedTime(&ms, start, end),
           "report event timing support", supported);
    destroy(start);
    destroy(end);
    return ms;
  }
};
}  // namespace infini::rt::test

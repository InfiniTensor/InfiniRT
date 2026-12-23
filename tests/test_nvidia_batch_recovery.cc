#include <dirent.h>

#include "nvidia_reclaim_fixture.h"

namespace {
int thread_count() {
  auto* dir = opendir("/proc/self/task");
  CHECK(dir != nullptr);
  int count = 0;
  while (auto* entry = readdir(dir))
    if (entry->d_name[0] != '.') ++count;
  CHECK(closedir(dir) == 0);
  return count;
}

void sealed(ExecutionContext ctx, Gate start, Gate tail, bool create) {
  auto queue = std::make_unique<CompletionQueue>(ctx);
  Resources prior;
  prior.hold(ctx.workspace(4096));
  queue->submit_async(std::move(prior), [] {}).wait();
  queue->poll();

  int signals = 0;
  Resources first;
  first.hold(std::shared_ptr<void>(nullptr, [&](void*) {
    ++signals;
    tail.open();
  }));
  queue->submit(std::move(first), [&] { start.close_on(ctx.stream); });
  queue->poll();
  CHECK(signals == 0);
  cudaEvent_t marker;
  CHECK(cudaEventCreate(&marker) == cudaSuccess);
  CHECK(cudaEventRecord(marker, ctx.stream) == cudaSuccess);
  auto owner = std::make_shared<int>(0);
  std::weak_ptr<int> unknown = owner;
  Resources second;
  second.hold(std::move(owner));
  queue->submit(std::move(second), [&] { tail.close_on(ctx.stream); });
  start.open();
  CHECK(cudaEventSynchronize(marker) == cudaSuccess);
  CHECK(cudaEventDestroy(marker) == cudaSuccess);
  records = 0;
  fail_create = create;
  fail_record = !create;
  with_watchdog(tail, [&] {
    try {
      queue->poll();
      CHECK(false);
    } catch (const std::exception&) {
      CHECK(!unknown.expired());
    }
    CHECK(signals == 1);
    queue->drain();
    CHECK(unknown.expired());
  });
  CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
  CHECK(!fail_create && !fail_record && records == (create ? 1 : 2));
  CHECK(signals == 1);
}

void failed_batches(ExecutionContext ctx) {
  int baseline = 0;
  for (int i = 0; i <= 6; ++i) {
    std::weak_ptr<int> unconfirmed;
    {
      CompletionQueue queue(ctx);
      Resources ready;
      auto storage = Storage::allocate(ctx.device, 4096);
      allocation = const_cast<void*>(storage.data());
      frees = 0;
      ready.hold(storage);
      storage = Storage::allocate(ctx.device, 0);
      queue.submit_async(std::move(ready), [] {}).wait();
      if (i == 0) {
        queue.drain();
      } else {
        auto owner = std::make_shared<int>(i);
        unconfirmed = owner;
        Resources pending;
        pending.hold(std::move(owner));
        int callbacks = 0;
        queue.submit(std::move(pending), [&] { ++callbacks; });
        records = 0;
        for (int attempt = 0; attempt < 3; ++attempt) {
          fail_record = true;
          try {
            if (attempt == 0)
              queue.poll();
            else if (attempt == 1)
              queue.submit({}, [&] { ++callbacks; });
            else
              queue.drain();
            CHECK(false);
          } catch (const std::exception&) {
            CHECK(!unconfirmed.expired() && callbacks == 1);
          }
        }
        queue.drain();
        CHECK(records == 4 && unconfirmed.expired());
        queue.submit({}, [&] { ++callbacks; });
        queue.drain();
        CHECK(callbacks == 2);
      }
    }
    if (i == 0)
      baseline = thread_count();
    else
      CHECK(records == 5 && unconfirmed.expired());
    CHECK(frees == 1);
  }
  auto deadline = std::chrono::steady_clock::now() + 2s;
  while (thread_count() > baseline) {
    CHECK(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(10ms);
  }
}
}  // namespace

int main(int argc, char** argv) {
  return on_device([&](ExecutionContext ctx) {
    if (argc == 2 && std::strcmp(argv[1], "--sealed") == 0)
      return with_gates(ctx, [&](Gate start, Gate tail) {
        for (bool create : {false, true}) sealed(ctx, start, tail, create);
      });
    failed_batches(ctx);
    return 0;
  });
}

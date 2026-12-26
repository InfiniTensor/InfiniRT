#include <memory>
#include <stdexcept>

#include "../src/completion_queue.h"

namespace {
using namespace infini::rt;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void failed(F operation) {
  try {
    operation();
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("expected backend error");
}

void batched_cleanup() {
  struct Ops {
    int* destroyed;
    int next = 0;
    int create() { return ++next; }
    void record(int, int) {}
    bool ready(int) { return false; }
    void wait(int) {}
    void destroy(int) {
      if (++*destroyed == 1) throw std::runtime_error("destroy");
    }
  };
  int destroyed = 0;
  detail::CompletionQueue<int, int, std::shared_ptr<int>, Ops> queue(
      Ops{&destroyed});
  auto owner = std::make_shared<int>(0);
  queue.retire(1, owner);
  queue.retire(2, owner);
  // Seal both lanes before waiting so the second cannot reuse the first
  // event. This exercises destruction of two independent native handles.
  queue.collect(false, true);
  failed([&] { queue.collect(true); });
  check(queue.drained() && destroyed == 2 && owner.use_count() == 1,
        "cleanup failure blocked another event");
  queue.retire(1, owner);
  queue.collect(true);
  check(destroyed == 3, "destroyed event retried");
}

void move_only_batches() {
  struct Ops {
    int& created;

    bool& ready_now;

    int create() { return ++created; }

    void record(int, int) {}

    bool ready(int) { return ready_now; }

    void wait(int) {}

    void destroy(int) {}
  };

  struct Owner {
    int& released;

    explicit Owner(int& count) : released(count) {}

    ~Owner() { ++released; }
  };
  int created = 0, released = 0;
  bool ready = false;
  detail::CompletionQueue<int, int, std::unique_ptr<Owner>, Ops> queue(
      Ops{created, ready});
  for (int round = 0; round < 3; ++round) {
    ready = false;
    for (int size : {1, 16}) {
      for (int i = 0; i < size; ++i)
        queue.retire(1, std::make_unique<Owner>(released));
      queue.collect(false, true);
    }
    check(released == round * 17, "pending batch released an owner");
    ready = true;
    queue.collect(false, true);
    check(released == (round + 1) * 17 && created == 2 && queue.empty(),
          "completed batch retained owners or lost reusable events");
  }
  queue.collect(true);
  check(queue.drained() && released == 51, "drain released owners twice");
}

void deferred_checkpoint() {
  struct Permit {
    bool active = false;
    static bool completed(int stream, bool wait) {
      if (stream == 1 && !wait) throw std::runtime_error("query failed");
      return wait || stream == 2;
    }
  };
  struct Ops {
    int create() { throw std::logic_error("created during release"); }
    void record(int, int) { throw std::logic_error("recorded during release"); }
    bool ready(int) { return false; }
    void wait(int) {}
    void destroy(int) {}
  };
  detail::CompletionQueue<int, int, std::shared_ptr<int>, Ops, Permit> queue;
  auto owner = std::make_shared<int>(0);
  queue.retire(2, owner);
  queue.collect(false, true);
  check(!queue.deferred() && owner.use_count() == 1, "idle batch retained");
  queue.retire(3, owner);
  queue.collect(false, true);
  check(queue.deferred() && owner.use_count() == 2, "busy batch retired");
  queue.retire(1, owner);
  failed([&] { queue.collect(false, true); });
  check(queue.deferred() && owner.use_count() == 3, "query lost ownership");
  queue.collect(true);
  check(queue.drained() && !queue.deferred() && owner.use_count() == 1,
        "stream wait did not retire deferred batches");
}

// A failed seal must not hide earlier completions, consume the failed
// batch, or expose its unrecorded event to observation.
void recover_marker(bool create_failure, int failures) {
  struct Fault {};
  struct Counts {
    int attempts = 0, created = 0, destroyed = 0;
    bool recorded = false, ready = false;
  } c;
  struct Ops {
    Counts& c;
    bool create_failure;
    int failures;
    int create() {
      if (create_failure && c.created && ++c.attempts <= failures)
        throw Fault{};
      return ++c.created;
    }
    void record(int, int) {
      if (!c.ready) return;
      if (!create_failure && ++c.attempts <= failures) throw Fault{};
      c.recorded = true;
    }
    bool ready(int event) {
      check(event == 1 || c.recorded, "queried failed event");
      return c.ready && (!create_failure || c.recorded);
    }
    void wait(int event) { ready(event); }
    void destroy(int) { ++c.destroyed; }
  };
  detail::CompletionQueue<int, int, std::shared_ptr<int>, Ops> queue(
      Ops{c, create_failure, failures});
  auto earlier = std::make_shared<int>(0), later = std::make_shared<int>(1);
  queue.retire(1, earlier);
  queue.collect(false, true);
  c.ready = true;
  queue.retire(1, later);
  for (int i = 0; i < failures; ++i) {
    try {
      queue.collect(i != 0, true);
      throw std::runtime_error("lost marker error");
    } catch (const Fault&) {
      check(queue.deferred() &&
                earlier.use_count() == (create_failure ? 2 : 1) &&
                later.use_count() == 2 && !queue.drained(),
            "failed seal lost ownership or blocked earlier work");
    }
  }
  queue.collect(true);
  check(queue.drained() && earlier.use_count() == 1 && later.use_count() == 1 &&
            c.created == c.destroyed && c.attempts == failures + 1,
        "marker did not recover");
}

}  // namespace

int main() {
  batched_cleanup();
  move_only_batches();
  deferred_checkpoint();
  for (int failures : {1, 3, 32})
    for (bool create : {true, false}) recover_marker(create, failures);
}

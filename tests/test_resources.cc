#include <infini/rt/execution.h>

#include <cstdlib>
#include <new>
#include <utility>

using namespace infini::rt;

static thread_local int fail_at = 0;
void* operator new(std::size_t n) {
  if (fail_at && --fail_at == 0) throw std::bad_alloc{};
  if (auto p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc{};
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

#define CHECK(x)               \
  do {                         \
    if (!(x)) return __LINE__; \
  } while (false)

// Only storage metadata is used. Synthetic extents exercise the full byte
// counter without requiring an accelerator or allocating a huge buffer.
static Storage storage(std::size_t bytes) {
  auto owner = std::make_shared<char>();
  return Storage::import(Device(Device::Type::kCpu, 0), owner.get(), bytes,
                         owner, MemoryKind::Host);
}

static bool fits(Resources& batch, const Storage& s) {
  try {
    batch.hold(s);
    return true;
  } catch (const std::length_error&) {
    return false;
  }
}

int main() {
  for (int fault : {1, 2, 0}) {
    Resources dst, src;
    std::weak_ptr<void> old, first;
    {
      auto a = storage(80), b = storage(16);
      old = a.retain();
      first = b.retain();
      dst.hold(a);
      src.hold(b);
      src.hold(storage(32));
      bool failed = false;
      fail_at = fault;
      try {
        dst = src;
      } catch (const std::bad_alloc&) {
        failed = true;
      }
      fail_at = 0;
      CHECK(failed == (fault != 0));
      CHECK(old.use_count() == (failed ? 2 : 1));
      CHECK(first.use_count() == (failed ? 2 : 3));
      dst.hold(failed ? a : b);
    }
    src = {};
    CHECK(old.use_count() == (fault ? 1 : 0));
    CHECK(first.use_count() == (fault ? 0 : 1));
    dst = {};
    CHECK(old.expired() && first.expired());
  }

  Resources batch;
  auto a = storage(80);
  batch.hold(a);
  Resources moved(std::move(batch));
  for (int i = 0; i < 2; ++i) {
    // Exactly SIZE_MAX must fit after each move, including re-holding a.
    CHECK(fits(batch, a));
    CHECK(fits(batch, storage(SIZE_MAX / 2)));
    CHECK(fits(batch, storage(SIZE_MAX / 2 - 79)));
    CHECK(!fits(batch, storage(1)));
    CHECK(a.retain().use_count() == 4);
    moved = std::move(batch);
    CHECK(a.retain().use_count() == 3);
  }
}

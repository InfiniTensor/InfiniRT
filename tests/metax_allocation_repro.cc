// Run one mode per fresh process on an idle C500. The two native modes
// compile with plain g++ and -lmcruntime, independently of InfiniRT.
#include <mcr/mc_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#ifdef WITH_METAX
#include <infini/rt.h>
#endif

#define CHECK(expr)                                                   \
  do {                                                                \
    auto status = (expr);                                             \
    if (status != mcSuccess) {                                        \
      std::fprintf(stderr, "%s failed: %d\n", #expr, int(status));     \
      return 2;                                                       \
    }                                                                 \
  } while (false)

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) return 3;
  const std::string_view mode(argv[1]);
  bool through_rt = false;
#ifdef WITH_METAX
  namespace rt = infini::rt::runtime;
  through_rt = mode == "rt" || mode == "rt-direct";
  if (through_rt) {
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kMetax);
    if (mode == "rt-direct") setenv("INFINIRT_MEMORY_POLICY", "direct", 1);
  }
#endif
  if (!through_rt && mode != "sync" && mode != "async") return 3;
  CHECK(mcSetDevice(argc == 3 ? std::atoi(argv[2]) : 0));
  mcStream_t stream{};
  CHECK(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
  auto alloc = [&](void*& p, std::size_t n) {
#ifdef WITH_METAX
    if (through_rt) return rt::MallocAsync(&p, n, stream);
#endif
    return mode == "sync" ? mcMalloc(&p, n) : mcMallocAsync(&p, n, stream);
  };
  auto drop = [&](void* p) {
#ifdef WITH_METAX
    if (through_rt) return rt::FreeAsync(p, stream);
#endif
    return mode == "sync" ? mcFree(p) : mcFreeAsync(p, stream);
  };
  // Preserve allocation order and sizes from the reduced training trace.
  constexpr std::size_t mib = 1 << 20, x = 1342504960, z = 552462336;
  void *small[16]{}, *keep{}, *t{}, *g1{}, *g2{}, *a{}, *b{}, *c{}, *d{}, *e{};
  for (auto& p : small) CHECK(alloc(p, 16 * mib));
  CHECK(alloc(keep, 512 * mib));
  CHECK(alloc(t, x));
  CHECK(mcMalloc(&g2, 1022 * mib));
  CHECK(mcMalloc(&g1, 3072 * mib));
  CHECK(alloc(a, x));
  CHECK(drop(t));
  for (auto p : small) CHECK(drop(p));
  CHECK(mcFree(g1));
  CHECK(alloc(b, 2349383680));
  CHECK(mcFree(g2));
  CHECK(alloc(c, x));
  CHECK(alloc(d, z));
  CHECK(alloc(e, z));
  CHECK(mcStreamSynchronize(stream));
  auto p = reinterpret_cast<std::uintptr_t>(d);
  auto q = reinterpret_cast<std::uintptr_t>(e);
  auto distance = p < q ? q - p : p - q;
  std::printf("%s d=%p e=%p overlap=%zu\n", argv[1], d, e,
              distance < z ? z - distance : 0);
  // Never access potentially aliased allocations. Release only after the
  // check, and only through the RT path whose physical allocator is guarded.
  if (distance < z) return 14;
#ifdef WITH_METAX
  if (through_rt) {
    for (void* p : {a, b, c, d, e, keep}) CHECK(drop(p));
    CHECK(rt::DeviceSynchronize());
    CHECK(rt::ReleaseMemoryPool());
  }
#endif
  return 0;
}

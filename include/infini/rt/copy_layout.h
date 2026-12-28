#pragma once
#include <infini/rt.h>

#include <limits>

namespace infini::rt::copy_layout {
// Internal building blocks for validated, nonempty, same-dtype views. The
// logical extent may be a slice of dst, and src may broadcast into it.
// No address, allocation, stream or context is retained by these helpers.
struct Suffix {
  std::size_t rank;      // number of axes before the contiguous suffix
  std::size_t elements;  // contiguous elements per run
};

inline Suffix suffix(const TensorView& extent, const TensorView& src,
                     const TensorView& dst) {
  auto rank = extent.ndim();
  const auto pad = rank - src.ndim();
  std::size_t run = 1;
  while (rank) {
    const auto i = rank - 1;
    if (extent.size(i) != 1 && (i < pad || src.size(i - pad) == 1 ||
                                src.stride(i - pad) != std::ptrdiff_t(run) ||
                                dst.stride(i) != std::ptrdiff_t(run)))
      break;
    run *= extent.size(i);
    --rank;
  }
  return {rank, run};
}

// Byte pitches must fit even on SDKs with signed 32-bit parameters.
// Check before multiplying potentially large element strides.
inline bool pitchable(std::size_t rows, std::size_t run, std::size_t width,
                      std::ptrdiff_t from, std::ptrdiff_t to) {
  constexpr auto limit = std::numeric_limits<int>::max();
  const auto valid = [&](std::ptrdiff_t s) {
    return s >= std::ptrdiff_t(run) && std::size_t(s) <= limit / width;
  };
  return rows >= 4 && rows <= limit && valid(from) && valid(to);
}

// Submit one validated region on a borrowed stream. The caller owns
// ordering, endpoint lifetimes and completion, including on errors.
template <class Native = runtime::generated_detail::DefaultErrorRuntime>
inline auto submit_rows(runtime::Stream stream, void* dst,
                        std::size_t dst_pitch, const void* src,
                        std::size_t src_pitch, std::size_t bytes,
                        std::size_t rows) {
  return Native::Memcpy2DAsync(dst, dst_pitch, src, src_pitch, bytes, rows,
                               Native::kMemcpyDeviceToDevice, stream);
}
}  // namespace infini::rt::copy_layout

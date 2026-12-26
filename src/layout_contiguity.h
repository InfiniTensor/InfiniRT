#pragma once

#include <cstddef>
#include <limits>

namespace infini::rt::detail {

// Strides are measured in elements. A singleton axis never advances the
// address. Empty layouts never access storage, regardless of other strides.
template <class Shape, class Strides>
bool IsContiguousLayout(const Shape& shape, const Strides& strides) {
  if (shape.size() != strides.size()) return false;
  if (shape.size() == 0 || !shape[0]) return true;
  // A reversed or strided last axis still admits an empty outer layout.
  const auto last = shape.size() - 1;
  if (shape[last] > 1 && strides[last] != 1) {
    for (std::size_t i = 1; i < last; ++i)
      if (!shape[i]) return true;
    return false;
  }
  std::size_t expected = 1;
  for (auto i = shape.size(); i-- > 0;) {
    const auto n = shape[i];
    if (!n) return true;
    if (n == 1) continue;
    if (strides[i] < 0 || static_cast<std::size_t>(strides[i]) != expected ||
        expected > std::numeric_limits<std::size_t>::max() / n) {
      // Axis zero was checked above. An empty axis in the remaining
      // prefix still makes the entire layout contiguous.
      while (i > 1) {
        if (!shape[--i]) return true;
      }
      return false;
    }
    expected *= n;
  }
  return true;
}

}  // namespace infini::rt::detail

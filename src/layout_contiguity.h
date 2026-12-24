#pragma once

#include <cstddef>
#include <limits>

namespace infini::rt::detail {
// Strides are measured in elements. A singleton axis never advances the
// address. Empty layouts never access storage, regardless of other strides.
template <class Shape, class Strides>
bool IsContiguousLayout(const Shape& shape, const Strides& strides) {
  if (shape.size() != strides.size()) return false;
  for (auto n : shape)
    if (!n) return true;
  std::size_t expected = 1;
  for (auto i = shape.size(); i-- > 0;) {
    if (shape[i] == 1) continue;
    if (strides[i] < 0 || static_cast<std::size_t>(strides[i]) != expected)
      return false;
    if (expected > std::numeric_limits<std::size_t>::max() / shape[i])
      return false;
    expected *= shape[i];
  }
  return true;
}
}  // namespace infini::rt::detail

#ifndef INFINI_RT_PUBLIC_H_
#define INFINI_RT_PUBLIC_H_

#include <infini/rt/generated.h>

#include <type_traits>

// Extension declarations depend on the generated backend types.
#include <infini/rt/extensions.h>

namespace infini::rt::runtime {
// Typed output pointers use the same byte counts, ownership and error codes
// as the void** entry points. Never write through a reinterpreted T**.
template <class T,
          std::enable_if_t<std::is_object_v<T> && !std::is_const_v<T> &&
                               !std::is_volatile_v<T>,
                           int> = 0>
inline Error Malloc(T** ptr, std::size_t bytes) {
  void* raw = nullptr;
  auto status = Malloc(ptr ? &raw : nullptr, bytes);
  if (ptr) *ptr = static_cast<T*>(raw);
  return status;
}

template <class T,
          std::enable_if_t<std::is_object_v<T> && !std::is_const_v<T> &&
                               !std::is_volatile_v<T>,
                           int> = 0>
inline Error MallocAsync(T** ptr, std::size_t bytes, Stream stream) {
  void* raw = nullptr;
  auto status = MallocAsync(ptr ? &raw : nullptr, bytes, stream);
  if (ptr) *ptr = static_cast<T*>(raw);
  return status;
}
}  // namespace infini::rt::runtime

#endif

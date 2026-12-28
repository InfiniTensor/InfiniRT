#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <utility>

// Include in exactly one translation unit per instrumented test executable.
namespace {
thread_local std::size_t allocations = 0, deallocations = 0;

template <class F>
std::size_t CountAllocations(F&& operation) {
  const auto before = allocations;
  std::forward<F>(operation)();
  return allocations - before;
}

template <class F>
std::size_t CountDeallocations(F&& operation) {
  const auto before = deallocations;
  std::forward<F>(operation)();
  return deallocations - before;
}
}  // namespace

void* operator new(std::size_t size) {
  auto* p = std::malloc(size ? size : 1);
  if (!p) throw std::bad_alloc{};
  ++allocations;
  return p;
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept {
  if (p) ++deallocations;
  std::free(p);
}
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept {
  ::operator delete[](p);
}

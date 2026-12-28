#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace infini::rt::detail {

// Intrusive digital search tree. Each level consumes one bit of the
// length. The two children partition the remaining keys by that bit.
// Node addresses, and not device memory, carry all bookkeeping. Equal
// lengths form a list so the common pop/push case needs no tree surgery.
template <class Block>
struct ExtentLink {
  Block *left = nullptr, *right = nullptr;
  Block *prev = nullptr, *next = nullptr;
  std::size_t largest = 0;
};

template <class Block, ExtentLink<Block> Block::* Member,
          auto Key = &Block::size>
class FreeExtents {
  static auto& link(Block* p) { return p->*Member; }
  static std::size_t key(Block* p) { return p->*Key; }
  static std::size_t maximum(Block* p) { return p ? link(p).largest : 0; }
  static void refresh(Block* p) {
    auto& l = link(p);
    l.largest = std::max({key(p), maximum(l.left), maximum(l.right)});
  }
  // Lengths are in bytes. Start at the highest bit used by this arena.
  std::size_t top_ = 1;
  Block* root_ = nullptr;

  static Block* detach_leaf(Block*& p) {
    auto& l = link(p);
    if (!l.left && !l.right) {
      auto* leaf = p;
      p = nullptr;
      return leaf;
    }
    auto* leaf = detach_leaf(l.left ? l.left : l.right);
    refresh(p);
    return leaf;
  }

  static void erase(Block*& root, Block* item, std::size_t bit) {
    assert(root);
    auto& l = link(root);
    if (root != item) {
      erase((key(item) & bit) ? l.right : l.left, item, bit >> 1);
      refresh(root);
      return;
    }
    if (l.next) {
      root = l.next;
      auto& next = link(root);
      next.prev = nullptr;
      next.left = l.left;
      next.right = l.right;
      next.largest = l.largest;
    } else if (l.left || l.right) {
      root = detach_leaf(l.left ? l.left : l.right);
      link(root).left = l.left;
      link(root).right = l.right;
      refresh(root);
    } else {
      root = nullptr;
    }
  }

 public:
  explicit FreeExtents(std::size_t capacity = 0) {
    while (top_ <= capacity / 2) top_ <<= 1;
  }

  std::size_t largest() const { return maximum(root_); }

  Block* fit(std::size_t size) const {
    Block* best = nullptr;
    for (auto* p = root_; p && maximum(p) >= size;) {
      if (key(p) == size) return p;
      if (key(p) > size && (!best || key(p) < key(best))) best = p;
      auto& l = link(p);
      p = maximum(l.left) >= size ? l.left : l.right;
    }
    return best;
  }

  // Follow the prefix of the exclusive limit. A left subtree skipped
  // at a set bit lies entirely below the limit.
  std::size_t largest_below(std::size_t limit) const {
    if (largest() < limit) return largest();
    std::size_t best = 0, bit = top_;
    for (auto* p = root_; p; bit >>= 1) {
      if (key(p) < limit) best = std::max(best, key(p));
      const auto& l = link(p);
      if (limit & bit) best = std::max(best, maximum(l.left));
      p = (limit & bit) ? l.right : l.left;
    }
    return best;
  }

  // Only filtered lookups need to visit peers or a larger size class.
  template <class Accept>
  Block* fit_if(std::size_t size, Accept accept) const {
    while (auto* head = fit(size)) {
      for (auto* p = head; p; p = link(p).next)
        if (accept(*p)) return p;
      if (key(head) == SIZE_MAX) break;
      size = key(head) + 1;
    }
    return nullptr;
  }

  void insert(Block* p) {
    auto** pos = &root_;
    auto bit = top_;
    while (*pos) {
      auto& l = link(*pos);
      if (key(*pos) == key(p)) {
        auto& added = link(p);
        added = l;
        added.next = *pos;
        l.prev = p;
        l.left = l.right = nullptr;
        l.largest = 0;
        *pos = p;
        return;
      }
      assert(bit);
      l.largest = std::max(l.largest, key(p));
      pos = (key(p) & bit) ? &l.right : &l.left;
      bit >>= 1;
    }
    link(p).largest = key(p);
    *pos = p;
  }

  void remove(Block* p) {
    auto& l = link(p);
    if (root_ == p && !l.next && !l.left && !l.right) {
      root_ = nullptr;
      l.largest = 0;
      return;
    }
    if (l.prev) {
      link(l.prev).next = l.next;
      if (l.next) link(l.next).prev = l.prev;
    } else {
      erase(root_, p, top_);
    }
    l = {};
  }
};
}  // namespace infini::rt::detail

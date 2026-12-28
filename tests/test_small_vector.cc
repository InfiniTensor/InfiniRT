#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <new>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "allocation_counter.h"
#include "common/small_vector.h"
#include "test_helper.h"

namespace {

using Inline4 = infini::rt::detail::SmallVector<std::size_t, 4>;
using Inline8 = infini::rt::detail::SmallVector<std::size_t, 8>;
using HeapAllocation = Inline4::HeapAllocation;
using infini::rt::test::TestContext;

static_assert(std::is_copy_constructible_v<Inline4>);
static_assert(std::is_move_constructible_v<Inline4>);
static_assert(std::is_copy_assignable_v<Inline4>);
static_assert(std::is_move_assignable_v<Inline4>);
static_assert(
    std::is_constructible_v<Inline4, std::size_t, const std::size_t&>);
static_assert(!std::is_copy_constructible_v<HeapAllocation>);
static_assert(!std::is_copy_assignable_v<HeapAllocation>);
static_assert(std::is_nothrow_move_constructible_v<HeapAllocation>);
static_assert(std::is_nothrow_move_assignable_v<HeapAllocation>);

template <class Values>
bool ValuesEqual(const Values& values,
                 std::initializer_list<std::size_t> expected) {
  return values.size() == expected.size() &&
         std::equal(expected.begin(), expected.end(), values.data());
}

void TestConstruction(TestContext* context) {
  Inline4 empty;
  RT_EXPECT(context, empty.empty());
  RT_EXPECT(context, empty.size() == std::size_t{0});
  RT_EXPECT(context, empty.capacity() == std::size_t{4});

  const std::size_t* null_range = nullptr;
  Inline4 empty_pointer_range{null_range, null_range};
  RT_EXPECT(context, empty_pointer_range.empty());

  Inline4 counted(3);
  RT_EXPECT(context, ValuesEqual(counted, {0, 0, 0}));

  Inline4 empty_filled(0, 7);
  RT_EXPECT(context, empty_filled.empty());

  Inline4 inline_filled;
  const std::size_t inline_fill_allocations =
      CountAllocations([&] { inline_filled = Inline4(4, 7); });
  RT_EXPECT(context, ValuesEqual(inline_filled, {7, 7, 7, 7}));
  RT_EXPECT(context, inline_fill_allocations == std::size_t{0});
  RT_EXPECT(context, inline_filled.capacity() == std::size_t{4});

  Inline4 overflow_filled;
  const std::size_t overflow_fill_allocations =
      CountAllocations([&] { overflow_filled = Inline4(5, 9); });
  RT_EXPECT(context, ValuesEqual(overflow_filled, {9, 9, 9, 9, 9}));
  RT_EXPECT(context, overflow_fill_allocations == std::size_t{1});
  RT_EXPECT(context, overflow_filled.capacity() == std::size_t{5});

  Inline4 inline_values{1, 2, 3, 4};
  RT_EXPECT(context, inline_values.capacity() == std::size_t{4});

  Inline4 overflow_values{1, 2, 3, 4, 5};
  RT_EXPECT(context, overflow_values.capacity() >= 5);

  const std::array<std::size_t, 3> iterator_source{2, 4, 6};
  Inline4 iterator_range(iterator_source.begin(), iterator_source.end());
  RT_EXPECT(context, ValuesEqual(iterator_range, {2, 4, 6}));

  std::istringstream input_stream{"5 7 9"};
  Inline4 input_range(std::istream_iterator<std::size_t>{input_stream},
                      std::istream_iterator<std::size_t>{});
  RT_EXPECT(context, ValuesEqual(input_range, {5, 7, 9}));

  const std::vector<std::size_t> container_source{3, 6, 9};
  Inline4 container_range(container_source);
  RT_EXPECT(context, ValuesEqual(container_range, {3, 6, 9}));

  Inline8 wider_inline{1, 2, 3, 4, 5, 6, 7, 8};
  RT_EXPECT(context, wider_inline.capacity() == std::size_t{8});
  RT_EXPECT(context, ValuesEqual(wider_inline, {1, 2, 3, 4, 5, 6, 7, 8}));
}

void TestAccessorsAndIterators(TestContext* context) {
  Inline4 values{1, 2, 3};
  RT_EXPECT(context, values.size() == std::size_t{3});
  RT_EXPECT(context, !values.empty());
  RT_EXPECT(context, values.data() == values.begin());
  RT_EXPECT(context, values.end() == values.data() + values.size());

  values.front() = 4;
  values[1] = 5;
  values.back() = 6;
  RT_EXPECT(context, *values.begin() == std::size_t{4});
  RT_EXPECT(context, values.data()[1] == std::size_t{5});
  RT_EXPECT(context, *(values.end() - 1) == std::size_t{6});

  const Inline4& const_values = values;
  RT_EXPECT(context, const_values.data() == const_values.begin());
  RT_EXPECT(context, const_values.begin() == const_values.cbegin());
  RT_EXPECT(context, const_values.end() == const_values.cend());
  RT_EXPECT(context, const_values.front() == std::size_t{4});
  RT_EXPECT(context, const_values[1] == std::size_t{5});
  RT_EXPECT(context, const_values.back() == std::size_t{6});
}

void TestEquality(TestContext* context) {
  const Inline4 values{1, 2, 3};
  const std::vector<std::size_t> equal_values{1, 2, 3};
  const std::vector<std::size_t> different_values{1, 2, 4};

  RT_EXPECT(context, values == equal_values);
  RT_EXPECT(context, equal_values == values);
  RT_EXPECT(context, values != different_values);
  RT_EXPECT(context, different_values != values);

  const Inline8 wider_equal{1, 2, 3};
  const Inline8 wider_different{1, 2, 4};
  RT_EXPECT(context, values == wider_equal && wider_equal == values);
  RT_EXPECT(context, values != wider_different && wider_different != values);
}

void TestMutation(TestContext* context) {
  Inline4 cleared{1, 2, 3, 4, 5};
  cleared.clear();
  RT_EXPECT(context, cleared.empty());
  RT_EXPECT(context, cleared.size() == std::size_t{0});

  Inline4 reserved{1, 2, 3};
  reserved.reserve(12);
  RT_EXPECT(context, reserved.capacity() >= 12);
  RT_EXPECT(context, ValuesEqual(reserved, {1, 2, 3}));
  const std::size_t reserved_capacity = reserved.capacity();
  reserved.reserve(6);
  RT_EXPECT(context, reserved.capacity() == reserved_capacity);

  Inline4 resized{1, 2};
  resized.resize(5);
  RT_EXPECT(context, ValuesEqual(resized, {1, 2, 0, 0, 0}));
  RT_EXPECT(context, resized.capacity() >= 5);
  resized.resize(1);
  RT_EXPECT(context, ValuesEqual(resized, {1}));

  Inline4 pushed;
  std::vector<std::size_t> pushed_expected;
  std::size_t previous_capacity = pushed.capacity();
  std::size_t growth_count = 0;
  for (std::size_t value = 0; value < 32; ++value) {
    pushed.push_back(value);
    pushed_expected.push_back(value);
    if (pushed.capacity() != previous_capacity) {
      const std::size_t new_capacity = pushed.capacity();
      RT_EXPECT(context, new_capacity > previous_capacity);
      if (new_capacity > previous_capacity) {
        RT_EXPECT(context,
                  new_capacity - previous_capacity >= previous_capacity / 2);
      }
      previous_capacity = new_capacity;
      ++growth_count;
    }
  }
  RT_EXPECT(context, pushed.size() == pushed_expected.size());
  RT_EXPECT(context, pushed.capacity() >= pushed.size());
  RT_EXPECT(context, growth_count >= 2);
  RT_EXPECT(context, pushed == pushed_expected);

  Inline4 assigned;
  assigned.assign({4, 5, 6});
  RT_EXPECT(context, ValuesEqual(assigned, {4, 5, 6}));
  const std::vector<std::size_t> range_values{8, 6, 4, 2, 0};
  assigned.assign(range_values.begin(), range_values.end());
  RT_EXPECT(context, assigned == range_values);

  std::istringstream assign_input_stream{"9 7 5"};
  Inline4 input_assigned;
  input_assigned.assign(std::istream_iterator<std::size_t>{assign_input_stream},
                        std::istream_iterator<std::size_t>{});
  RT_EXPECT(context, ValuesEqual(input_assigned, {9, 7, 5}));

  Inline4 heap_to_inline{1, 2, 3, 4, 5};
  heap_to_inline.assign({7, 8});
  RT_EXPECT(context, ValuesEqual(heap_to_inline, {7, 8}));
  RT_EXPECT(context, heap_to_inline.capacity() == std::size_t{4});

  Inline4 inline_to_heap{1, 2};
  inline_to_heap.assign({1, 2, 3, 4, 5});
  RT_EXPECT(context, ValuesEqual(inline_to_heap, {1, 2, 3, 4, 5}));
  RT_EXPECT(context, inline_to_heap.capacity() >= 5);
}

void TestHeapRelease(TestContext* context) {
  Inline4 inline_values{1, 2, 3};
  std::size_t* const inline_data = inline_values.data();
  HeapAllocation inline_allocation;
  const std::size_t inline_release_allocations = CountAllocations(
      [&] { inline_allocation = inline_values.ReleaseHeap(); });
  RT_EXPECT(context, inline_release_allocations == std::size_t{0});
  RT_EXPECT(context, inline_allocation.empty());
  RT_EXPECT(context, inline_values.data() == inline_data);
  RT_EXPECT(context, ValuesEqual(inline_values, {1, 2, 3}));

  Inline4 overflow_values{1, 2, 3, 4, 5};
  overflow_values.reserve(12);
  std::size_t* const overflow_data = overflow_values.data();
  const std::size_t overflow_size = overflow_values.size();
  const std::size_t overflow_capacity = overflow_values.capacity();
  RT_EXPECT(context, overflow_capacity > overflow_size);

  HeapAllocation allocation;
  const std::size_t overflow_release_allocations =
      CountAllocations([&] { allocation = overflow_values.ReleaseHeap(); });
  RT_EXPECT(context, overflow_release_allocations == std::size_t{0});
  RT_EXPECT(context, allocation.data() == overflow_data);
  RT_EXPECT(context, allocation.size() == overflow_size);
  RT_EXPECT(context, allocation.capacity() == overflow_capacity);
  RT_EXPECT(context, ValuesEqual(allocation, {1, 2, 3, 4, 5}));
  RT_EXPECT(context, overflow_values.empty());
  RT_EXPECT(context, overflow_values.capacity() == std::size_t{4});

  HeapAllocation second_allocation = overflow_values.ReleaseHeap();
  RT_EXPECT(context, second_allocation.empty());
  RT_EXPECT(context, overflow_values.empty());
  overflow_values.assign({9, 8});
  RT_EXPECT(context, ValuesEqual(overflow_values, {9, 8}));

  HeapAllocation moved_allocation;
  moved_allocation = std::move(allocation);
  RT_EXPECT(context, allocation.empty());
  RT_EXPECT(context, moved_allocation.data() == overflow_data);
  const std::size_t owner_deallocations = CountDeallocations(
      [&] { HeapAllocation final_allocation{std::move(moved_allocation)}; });
  RT_EXPECT(context, owner_deallocations == std::size_t{1});
  RT_EXPECT(context, moved_allocation.empty());

  Inline4 released_values{4, 3, 2, 1, 0};
  released_values.reserve(10);
  HeapAllocation released_allocation = released_values.ReleaseHeap();
  const std::size_t released_capacity = released_allocation.capacity();
  std::size_t* const released_data = released_allocation.release();
  RT_EXPECT(context, released_allocation.empty());
  RT_EXPECT(context, released_allocation.release() == nullptr);
  RT_EXPECT(context, released_data[0] == std::size_t{4});
  std::allocator<std::size_t> allocator;
  allocator.deallocate(released_data, released_capacity);
}

void TestCopySemantics(TestContext* context) {
  Inline4 inline_source{1, 2, 3};
  Inline4 inline_copy{inline_source};
  inline_source[0] = 9;
  RT_EXPECT(context, ValuesEqual(inline_copy, {1, 2, 3}));

  Inline4 overflow_source{1, 2, 3, 4, 5};
  Inline4 overflow_copy{overflow_source};
  overflow_source[0] = 9;
  RT_EXPECT(context, ValuesEqual(overflow_copy, {1, 2, 3, 4, 5}));

  Inline4 copy_assignment_source{4, 5, 6, 7, 8};
  Inline4 copy_assigned{0};
  copy_assigned = copy_assignment_source;
  copy_assignment_source[1] = 0;
  RT_EXPECT(context, ValuesEqual(copy_assigned, {4, 5, 6, 7, 8}));

  Inline4 inline_assignment_source{4, 5, 6};
  Inline4 heap_copy_assigned{0, 1, 2, 3, 4};
  heap_copy_assigned = inline_assignment_source;
  inline_assignment_source[0] = 0;
  RT_EXPECT(context, ValuesEqual(heap_copy_assigned, {4, 5, 6}));
  RT_EXPECT(context, heap_copy_assigned.capacity() == std::size_t{4});

  Inline4 self_assigned{1, 2, 3};
  self_assigned = self_assigned;
  RT_EXPECT(context, self_assigned == std::vector<std::size_t>({1, 2, 3}));
}

void TestMoveSemantics(TestContext* context) {
  Inline4 inline_construct_source{1, 2, 3};
  Inline4 inline_constructed{std::move(inline_construct_source)};
  RT_EXPECT(context, ValuesEqual(inline_constructed, {1, 2, 3}));
  inline_construct_source = Inline4{9};
  RT_EXPECT(context, ValuesEqual(inline_construct_source, {9}));

  Inline4 overflow_construct_source{1, 2, 3, 4, 5};
  Inline4 overflow_constructed{std::move(overflow_construct_source)};
  RT_EXPECT(context, ValuesEqual(overflow_constructed, {1, 2, 3, 4, 5}));
  overflow_construct_source = Inline4{9};
  RT_EXPECT(context, ValuesEqual(overflow_construct_source, {9}));

  Inline4 inline_assignment_source{4, 5, 6};
  Inline4 inline_assigned{0, 1, 2, 3, 4};
  inline_assigned = std::move(inline_assignment_source);
  RT_EXPECT(context, ValuesEqual(inline_assigned, {4, 5, 6}));
  RT_EXPECT(context, inline_assigned.capacity() == std::size_t{4});
  inline_assignment_source = Inline4{9};
  RT_EXPECT(context, ValuesEqual(inline_assignment_source, {9}));

  Inline4 overflow_assignment_source{4, 5, 6, 7, 8};
  Inline4 overflow_assigned{0};
  overflow_assigned = std::move(overflow_assignment_source);
  RT_EXPECT(context, ValuesEqual(overflow_assigned, {4, 5, 6, 7, 8}));
  overflow_assignment_source = Inline4{9};
  RT_EXPECT(context, ValuesEqual(overflow_assignment_source, {9}));

  Inline4 self_moved{1, 2, 3};
  self_moved = std::move(self_moved);
  RT_EXPECT(context, ValuesEqual(self_moved, {1, 2, 3}));
}

}  // namespace

int main() {
  TestContext context;

  TestConstruction(&context);
  TestAccessorsAndIterators(&context);
  TestEquality(&context);
  TestMutation(&context);
  TestHeapRelease(&context);
  TestCopySemantics(&context);
  TestMoveSemantics(&context);

  return context.ExitCode();
}

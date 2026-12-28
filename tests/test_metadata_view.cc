#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/metadata_view.h"
#include "common/small_vector.h"
#include "test_helper.h"

namespace {

using MetadataView = infini::rt::detail::MetadataView<std::size_t>;
using SmallVector = infini::rt::detail::SmallVector<std::size_t, 4>;
using infini::rt::test::TestContext;

static_assert(std::is_trivially_copyable_v<MetadataView>);
static_assert(std::is_nothrow_copy_constructible_v<MetadataView>);
static_assert(std::is_nothrow_copy_assignable_v<MetadataView>);
static_assert(std::is_same_v<MetadataView::reference, const std::size_t&>);
static_assert(std::is_same_v<MetadataView::pointer, const std::size_t*>);
static_assert(std::is_same_v<MetadataView::iterator, const std::size_t*>);
static_assert(std::is_same_v<decltype(std::declval<MetadataView&>().data()),
                             const std::size_t*>);
static_assert(std::is_same_v<decltype(std::declval<MetadataView&>().front()),
                             const std::size_t&>);
static_assert(std::is_same_v<decltype(std::declval<MetadataView&>().back()),
                             const std::size_t&>);
static_assert(std::is_same_v<decltype(std::declval<MetadataView&>()[0]),
                             const std::size_t&>);
static_assert(std::is_same_v<decltype(std::declval<MetadataView&>().begin()),
                             const std::size_t*>);

void TestEmptyView(TestContext* context) {
  const MetadataView empty;
  RT_EXPECT(context, empty.empty());
  RT_EXPECT(context, empty.size() == std::size_t{0});
  RT_EXPECT(context, empty.data() == nullptr);
  RT_EXPECT(context, empty.begin() == nullptr);
  RT_EXPECT(context, empty.end() == nullptr);
  RT_EXPECT(context, empty.cbegin() == empty.begin());
  RT_EXPECT(context, empty.cend() == empty.end());

  const std::array<std::size_t, 1> storage{7};
  const MetadataView empty_at_data{storage.data(), 0};
  RT_EXPECT(context, empty_at_data.begin() == storage.data());
  RT_EXPECT(context, empty_at_data.end() == storage.data());
}

void TestAccessors(TestContext* context) {
  std::array<std::size_t, 3> storage{2, 4, 6};
  const MetadataView view{storage.data(), storage.size()};

  RT_EXPECT(context, !view.empty());
  RT_EXPECT(context, view.size() == storage.size());
  RT_EXPECT(context, view.data() == storage.data());
  RT_EXPECT(context, view.front() == std::size_t{2});
  RT_EXPECT(context, view[1] == std::size_t{4});
  RT_EXPECT(context, view.back() == std::size_t{6});
  RT_EXPECT(context, view.begin() == view.cbegin());
  RT_EXPECT(context, view.end() == view.cend());
  RT_EXPECT(context, view.end() == storage.data() + storage.size());

  storage[1] = 8;
  RT_EXPECT(context, view[1] == std::size_t{8});
}

void TestViewEquality(TestContext* context) {
  const std::array<std::size_t, 3> values{1, 2, 3};
  const std::array<unsigned int, 3> equal_values{1, 2, 3};
  const std::array<unsigned int, 3> different_values{1, 2, 4};
  const MetadataView view{values.data(), values.size()};
  const infini::rt::detail::MetadataView<unsigned int> equal_view{
      equal_values.data(), equal_values.size()};
  const infini::rt::detail::MetadataView<unsigned int> different_view{
      different_values.data(), different_values.size()};

  RT_EXPECT(context, view == equal_view && equal_view == view);
  RT_EXPECT(context, view != different_view && different_view != view);
}

void TestRangeEquality(TestContext* context) {
  const std::array<std::size_t, 3> values{1, 2, 3};
  const MetadataView view{values.data(), values.size()};

  const std::array<std::size_t, 3> equal_array{1, 2, 3};
  const std::array<std::size_t, 3> different_array{1, 2, 4};
  RT_EXPECT(context, view == equal_array && equal_array == view);
  RT_EXPECT(context, view != different_array && different_array != view);

  const std::vector<std::size_t> equal_vector{1, 2, 3};
  const std::vector<std::size_t> shorter_vector{1, 2};
  RT_EXPECT(context, view == equal_vector && equal_vector == view);
  RT_EXPECT(context, view != shorter_vector && shorter_vector != view);

  const SmallVector equal_small_vector{1, 2, 3};
  const SmallVector different_small_vector{1, 2, 4};
  RT_EXPECT(context, view == equal_small_vector && equal_small_vector == view);
  RT_EXPECT(context,
            view != different_small_vector && different_small_vector != view);
}

}  // namespace

int main() {
  TestContext context;

  TestEmptyView(&context);
  TestAccessors(&context);
  TestViewEquality(&context);
  TestRangeEquality(&context);

  return context.ExitCode();
}

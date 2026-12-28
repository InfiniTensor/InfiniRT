#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/shape_strides_storage.h"
#include "test_helper.h"

namespace {

using ShapeStridesStorage =
    infini::rt::detail::ShapeStridesStorage<std::size_t, std::ptrdiff_t, 4>;
using DefaultStridesTag = infini::rt::detail::DefaultStridesTag;
using Shape = ShapeStridesStorage::Shape;
using Strides = ShapeStridesStorage::Strides;
using infini::rt::test::TestContext;

static_assert(std::is_copy_constructible_v<ShapeStridesStorage>);
static_assert(std::is_nothrow_move_constructible_v<ShapeStridesStorage>);
static_assert(!std::is_copy_assignable_v<ShapeStridesStorage>);
static_assert(!std::is_move_assignable_v<ShapeStridesStorage>);

template <typename T, typename Expected>
bool ValuesEqual(infini::rt::detail::MetadataView<T> actual,
                 std::initializer_list<Expected> expected) {
  return actual == std::vector<T>(expected.begin(), expected.end());
}

template <typename T>
void ExpectContiguous(TestContext* context,
                      infini::rt::detail::MetadataView<T> view,
                      std::string_view message) {
  context->Expect(view.data() == view.begin(), message);
  context->Expect(view.end() == view.data() + view.size(), message);

  for (std::size_t index = 0; index < view.size(); ++index) {
    context->Expect(&view[index] == view.data() + index, message);
  }
}

template <typename T>
class InputRange {
 public:
  explicit InputRange(std::istream* stream) : stream_(stream) {}

  std::istream_iterator<T> begin() const {
    return std::istream_iterator<T>{*stream_};
  }

  std::istream_iterator<T> end() const { return std::istream_iterator<T>{}; }

 private:
  std::istream* stream_;
};

void TestEmptyMetadata(TestContext* context) {
  const ShapeStridesStorage metadata;

  RT_EXPECT(context, metadata.shape().empty());
  RT_EXPECT(context, metadata.strides().empty());
  RT_EXPECT(context, metadata.shape().size() == std::size_t{0});
  RT_EXPECT(context, metadata.strides().size() == std::size_t{0});

  const Shape shape;
  const Strides strides;
  const ShapeStridesStorage explicit_empty{shape, strides};
  RT_EXPECT(context, explicit_empty.shape().empty());
  RT_EXPECT(context, explicit_empty.strides().empty());

  const std::array<std::size_t, 0> empty_shape{};
  const std::array<std::ptrdiff_t, 0> empty_strides{};
  const ShapeStridesStorage empty_array_metadata{empty_shape, empty_strides};
  RT_EXPECT(context, empty_array_metadata.shape().empty() &&
                         empty_array_metadata.strides().empty());
}

void TestInlineMetadata(TestContext* context) {
  const Shape shape{2, 3, 4, 5};
  const Strides strides{60, 20, 5, 1};
  const ShapeStridesStorage metadata{shape, strides};

  RT_EXPECT(context, ValuesEqual(metadata.shape(), {2, 3, 4, 5}));
  RT_EXPECT(context, ValuesEqual(metadata.strides(), {60, 20, 5, 1}));
  ExpectContiguous(context, metadata.shape(),
                   "Inline shape values should be contiguous.");
  ExpectContiguous(context, metadata.strides(),
                   "Inline stride values should be contiguous.");
  RT_EXPECT(context, metadata.shape_size() == std::size_t{4});
  RT_EXPECT(context, metadata.strides_size() == std::size_t{4});
  RT_EXPECT(context, metadata.shape_data() == metadata.shape().data());
  RT_EXPECT(context, metadata.strides_data() == metadata.strides().data());
}

void TestCombinedMetadata(TestContext* context) {
  const Shape shape{2, 3, 4, 5, 6};
  const Strides strides{360, 120, 30, 6, 1};
  const ShapeStridesStorage exact_lvalue{shape, strides};

  RT_EXPECT(context, ValuesEqual(exact_lvalue.shape(), {2, 3, 4, 5, 6}));
  RT_EXPECT(context, ValuesEqual(exact_lvalue.strides(), {360, 120, 30, 6, 1}));
  ExpectContiguous(context, exact_lvalue.shape(),
                   "Combined shape values should be contiguous.");
  ExpectContiguous(context, exact_lvalue.strides(),
                   "Combined stride values should be contiguous.");
  RT_EXPECT(context, exact_lvalue.shape_size() == std::size_t{5});
  RT_EXPECT(context, exact_lvalue.strides_size() == std::size_t{5});
  RT_EXPECT(context, exact_lvalue.shape_data() == exact_lvalue.shape().data());
  RT_EXPECT(context,
            exact_lvalue.strides_data() == exact_lvalue.strides().data());

  const std::array<unsigned int, 5> generic_shape{7, 8, 9, 10, 11};
  const std::array<int, 5> generic_strides{7920, 990, 110, 11, 1};
  const ShapeStridesStorage generic{generic_shape, generic_strides};
  RT_EXPECT(context, ValuesEqual(generic.shape(), {7, 8, 9, 10, 11}));
  RT_EXPECT(context, ValuesEqual(generic.strides(), {7920, 990, 110, 11, 1}));
}

void TestSplitRvalueMetadata(TestContext* context) {
  const ShapeStridesStorage temporary_values{Shape{2, 3, 4, 5, 6},
                                             Strides{360, 120, 30, 6, 1}};
  RT_EXPECT(context, ValuesEqual(temporary_values.shape(), {2, 3, 4, 5, 6}));
  RT_EXPECT(context,
            ValuesEqual(temporary_values.strides(), {360, 120, 30, 6, 1}));

  Shape shape{3, 4, 5, 6, 7};
  Strides strides{840, 210, 42, 7, 1};
  const ShapeStridesStorage pre_moved{std::move(shape), std::move(strides)};
  RT_EXPECT(context, ValuesEqual(pre_moved.shape(), {3, 4, 5, 6, 7}));
  RT_EXPECT(context, ValuesEqual(pre_moved.strides(), {840, 210, 42, 7, 1}));
  ExpectContiguous(context, pre_moved.shape(),
                   "Split shape values should be contiguous.");
  ExpectContiguous(context, pre_moved.strides(),
                   "Split stride values should be contiguous.");
}

ShapeStridesStorage CopyPastSourceLifetime(TestContext* context) {
  const ShapeStridesStorage source{Shape{2, 3, 4, 5, 6},
                                   Strides{360, 120, 30, 6, 1}};
  ShapeStridesStorage copy{source};

  RT_EXPECT(context, copy.shape().data() != source.shape().data());
  RT_EXPECT(context, copy.strides().data() != source.strides().data());

  return copy;
}

ShapeStridesStorage MovePastSourceLifetime() {
  ShapeStridesStorage source{Shape{3, 4, 5, 6, 7}, Strides{840, 210, 42, 7, 1}};
  ShapeStridesStorage moved{std::move(source)};

  return moved;
}

void TestCopyAndMoveOwnership(TestContext* context) {
  const ShapeStridesStorage copy = CopyPastSourceLifetime(context);
  RT_EXPECT(context, ValuesEqual(copy.shape(), {2, 3, 4, 5, 6}));
  RT_EXPECT(context, ValuesEqual(copy.strides(), {360, 120, 30, 6, 1}));

  const ShapeStridesStorage moved = MovePastSourceLifetime();
  RT_EXPECT(context, ValuesEqual(moved.shape(), {3, 4, 5, 6, 7}));
  RT_EXPECT(context, ValuesEqual(moved.strides(), {840, 210, 42, 7, 1}));
}

void TestMixedOwnership(TestContext* context) {
  Shape moved_shape{2, 3, 4, 5, 6};
  const Strides borrowed_strides{360, 120, 30, 6, 1};
  const ShapeStridesStorage shape_rvalue{std::move(moved_shape),
                                         borrowed_strides};
  RT_EXPECT(context, ValuesEqual(shape_rvalue.shape(), {2, 3, 4, 5, 6}));
  RT_EXPECT(context, ValuesEqual(shape_rvalue.strides(), {360, 120, 30, 6, 1}));

  const Shape borrowed_shape{3, 4, 5, 6, 7};
  Strides moved_strides{840, 210, 42, 7, 1};
  const ShapeStridesStorage strides_rvalue{borrowed_shape,
                                           std::move(moved_strides)};
  RT_EXPECT(context, ValuesEqual(strides_rvalue.shape(), {3, 4, 5, 6, 7}));
  RT_EXPECT(context,
            ValuesEqual(strides_rvalue.strides(), {840, 210, 42, 7, 1}));
}

void TestDefaultStrides(TestContext* context) {
  const Shape scalar;
  const ShapeStridesStorage empty{scalar, DefaultStridesTag{}};
  context->Expect(empty.shape().empty() && empty.strides().empty(),
                  "A scalar has no default strides.");

  Shape odd{7, 0, 5};
  const ShapeStridesStorage zero{odd, DefaultStridesTag{}};
  odd[2] = 9;
  RT_EXPECT(context, ValuesEqual(zero.shape(), {7, 0, 5}));
  RT_EXPECT(context, ValuesEqual(zero.strides(), {0, 5, 1}));

  const Shape vector{9};
  const ShapeStridesStorage one{vector, DefaultStridesTag{}};
  RT_EXPECT(context, ValuesEqual(one.strides(), {1}));

  const ShapeStridesStorage inline_metadata{Shape{2, 3, 4, 5},
                                            DefaultStridesTag{}};
  RT_EXPECT(context, ValuesEqual(inline_metadata.strides(), {60, 20, 5, 1}));

  Shape shape{2, 3, 4, 5, 6};
  const ShapeStridesStorage heap_metadata{std::move(shape),
                                          DefaultStridesTag{}};
  RT_EXPECT(context, ValuesEqual(heap_metadata.shape(), {2, 3, 4, 5, 6}));
  RT_EXPECT(context,
            ValuesEqual(heap_metadata.strides(), {360, 120, 30, 6, 1}));
}

void TestIndependentViewLengths(TestContext* context) {
  const ShapeStridesStorage longer_shape{Shape{2, 3, 4, 5, 6},
                                         Strides{20, 5, 1}};
  RT_EXPECT(context, longer_shape.shape().size() == std::size_t{5});
  RT_EXPECT(context, longer_shape.strides().size() == std::size_t{3});
  RT_EXPECT(context, longer_shape.shape_size() == std::size_t{5});
  RT_EXPECT(context, longer_shape.strides_size() == std::size_t{3});
  RT_EXPECT(context, ValuesEqual(longer_shape.shape(), {2, 3, 4, 5, 6}));
  RT_EXPECT(context, ValuesEqual(longer_shape.strides(), {20, 5, 1}));

  const ShapeStridesStorage longer_strides{Shape{2, 3, 4},
                                           Strides{360, 120, 30, 6, 1}};
  RT_EXPECT(context, longer_strides.shape().size() == std::size_t{3});
  RT_EXPECT(context, longer_strides.strides().size() == std::size_t{5});
  RT_EXPECT(context, longer_strides.shape_size() == std::size_t{3});
  RT_EXPECT(context, longer_strides.strides_size() == std::size_t{5});
}

void TestCombinedAlignment(TestContext* context) {
  using Compact = infini::rt::detail::ShapeStridesStorage<
      std::uint8_t, std::int64_t, 2>;
  const std::array<std::uint8_t, 3> shape{2, 3, 4};
  const std::array<std::int64_t, 3> strides{12, -4, 1};
  const Compact mixed{shape, strides};
  context->Expect(reinterpret_cast<std::uintptr_t>(mixed.strides_data()) %
                          alignof(std::int64_t) ==
                      0,
                  "Odd byte shapes should preserve stride alignment.");
  RT_EXPECT(context, ValuesEqual(mixed.shape(), {2, 3, 4}));
  RT_EXPECT(context, ValuesEqual(mixed.strides(), {12, -4, 1}));

  const std::array<std::size_t, 5> dimensions{1, 2, 3, 4, 5};
  const std::array<std::ptrdiff_t, 0> empty{};
  const ShapeStridesStorage no_steps{dimensions, empty};
  RT_EXPECT(context, ValuesEqual(no_steps.shape(), {1, 2, 3, 4, 5}));
  context->Expect(no_steps.strides().empty(),
                  "A zero-length tail needs no extra storage.");
}

void TestInputRanges(TestContext* context) {
  std::istringstream shape_stream{"2 3 4 5 6"};
  std::istringstream strides_stream{"360 120 30 6 1"};
  const InputRange<std::size_t> shape{&shape_stream};
  const InputRange<std::ptrdiff_t> strides{&strides_stream};
  const ShapeStridesStorage metadata{shape, strides};

  RT_EXPECT(context, ValuesEqual(metadata.shape(), {2, 3, 4, 5, 6}));
  RT_EXPECT(context, ValuesEqual(metadata.strides(), {360, 120, 30, 6, 1}));
}

}  // namespace

int main() {
  TestContext context;

  TestEmptyMetadata(&context);
  TestInlineMetadata(&context);
  TestCombinedMetadata(&context);
  TestSplitRvalueMetadata(&context);
  TestCopyAndMoveOwnership(&context);
  TestMixedOwnership(&context);
  TestDefaultStrides(&context);
  TestIndependentViewLengths(&context);
  TestCombinedAlignment(&context);
  TestInputRanges(&context);

  return context.ExitCode();
}

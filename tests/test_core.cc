#include <infini/rt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "test_helper.h"

namespace {

using infini::rt::DataType;
using infini::rt::Device;
using infini::rt::TensorView;

static_assert(std::is_copy_constructible_v<TensorView>,
              "`TensorView` should remain copy constructible.");
static_assert(std::is_move_constructible_v<TensorView>,
              "`TensorView` should remain move constructible.");
static_assert(!std::is_copy_assignable_v<TensorView>,
              "`TensorView` should not become copy assignable.");
static_assert(!std::is_move_assignable_v<TensorView>,
              "`TensorView` should not become move assignable.");
static_assert(
    !std::is_constructible_v<TensorView, std::vector<TensorView>>,
    "`TensorView` should not treat tensor containers as tensor-like.");
static_assert(
    std::is_same_v<decltype(std::declval<const TensorView&>().shape()),
                   TensorView::ShapeView>,
    "`TensorView` lvalues should expose a borrowed shape view.");
static_assert(
    std::is_same_v<decltype(std::declval<const TensorView&>().strides()),
                   TensorView::StridesView>,
    "`TensorView` lvalues should expose a borrowed strides view.");
static_assert(std::is_same_v<decltype(std::declval<TensorView&&>().shape()),
                             TensorView::Shape>,
              "`TensorView` rvalues should return an owning shape.");
static_assert(std::is_same_v<decltype(std::declval<TensorView&&>().strides()),
                             TensorView::Strides>,
              "`TensorView` rvalues should return owning strides.");
static_assert(
    std::is_same_v<decltype(std::declval<const TensorView&&>().shape()),
                   TensorView::Shape>,
    "Const `TensorView` rvalues should return an owning shape.");
static_assert(
    std::is_same_v<decltype(std::declval<const TensorView&&>().strides()),
                   TensorView::Strides>,
    "Const `TensorView` rvalues should return owning strides.");
static_assert(!std::is_convertible_v<TensorView::ShapeView, TensorView::Shape>,
              "A borrowed shape should not hide an owning allocation.");
static_assert(
    !std::is_convertible_v<TensorView::StridesView, TensorView::Strides>,
    "Borrowed strides should not hide an owning allocation.");
static_assert(noexcept(std::declval<const TensorView&>().shape()),
              "Borrowed shape access should be `noexcept`.");
static_assert(noexcept(std::declval<const TensorView&>().strides()),
              "Borrowed strides access should be `noexcept`.");
static_assert(noexcept(std::declval<const TensorView&>().size(0)),
              "Scalar size access should be `noexcept`.");
static_assert(noexcept(std::declval<const TensorView&>().stride(0)),
              "Scalar stride access should be `noexcept`.");
static_assert(noexcept(std::declval<const TensorView&>().ndim()),
              "Rank access should be `noexcept`.");
static_assert(noexcept(std::declval<const TensorView&>().numel()),
              "Element-count access should be `noexcept`.");

struct VectorTensorLike {
  void* data_value;

  std::vector<std::size_t> shape_value;

  DataType dtype_value;

  Device device_value;

  std::vector<std::ptrdiff_t> strides_value;

  mutable std::size_t data_call_count{0};

  mutable std::size_t shape_call_count{0};

  mutable std::size_t dtype_call_count{0};

  mutable std::size_t device_call_count{0};

  mutable std::size_t strides_call_count{0};

  void* data() const {
    ++data_call_count;
    return data_value;
  }

  std::vector<std::size_t> shape() const {
    ++shape_call_count;
    return shape_value;
  }

  DataType dtype() const {
    ++dtype_call_count;
    return dtype_value;
  }

  Device device() const {
    ++device_call_count;
    return device_value;
  }

  std::vector<std::ptrdiff_t> strides() const {
    ++strides_call_count;
    return strides_value;
  }
};

std::vector<std::size_t> MakeShape(std::size_t rank) {
  return std::vector<std::size_t>(rank, 2);
}

std::vector<std::ptrdiff_t> MakeContiguousStrides(
    const std::vector<std::size_t>& shape) {
  std::vector<std::ptrdiff_t> strides(shape.size());
  std::ptrdiff_t stride = 1;

  for (std::size_t index = shape.size(); index > 0; --index) {
    strides[index - 1] = stride;
    stride *= static_cast<std::ptrdiff_t>(shape[index - 1]);
  }

  return strides;
}

void TestDevice(infini::rt::test::TestContext* context) {
  const Device cpu{Device::Type::kCpu};
  const Device nvidia{Device::Type::kNvidia, 1};

  RT_EXPECT(context, cpu.type() == Device::Type::kCpu);
  RT_EXPECT(context, cpu.index() == 0);
  RT_EXPECT(context, nvidia.index() == 1);
  RT_EXPECT(context, Device::TypeFromString("cpu") == Device::Type::kCpu);
  RT_EXPECT(context, Device::StringFromType(Device::Type::kNvidia) == "nvidia");
  RT_EXPECT(context, cpu.ToString() == std::string{"cpu:0"});
  RT_EXPECT(context, cpu != nvidia);
}

void TestDataType(infini::rt::test::TestContext* context) {
  RT_EXPECT(context,
            infini::rt::kDataTypeToSize.at(DataType::kInt8) == std::size_t{1});
  RT_EXPECT(context, infini::rt::kDataTypeToSize.at(DataType::kFloat32) ==
                         std::size_t{4});
  RT_EXPECT(context,
            infini::rt::kDataTypeToDesc.at(DataType::kFloat64) == "float64");
  RT_EXPECT(context,
            infini::rt::kStringToDataType.at("uint16") == DataType::kUInt16);
  RT_EXPECT(context, DataType::kBool != DataType::kUInt8);
  RT_EXPECT(context,
            infini::rt::kDataTypeToSize.at(DataType::kBool) == std::size_t{1});
  RT_EXPECT(context, infini::rt::kDataTypeToDesc.at(DataType::kBool) == "bool");
  RT_EXPECT(context,
            infini::rt::kStringToDataType.at("bool") == DataType::kBool);
  RT_EXPECT(context,
            infini::rt::kStringToDataType.at("uint8") == DataType::kUInt8);
  RT_EXPECT(
      context,
      std::is_same_v<
          infini::rt::TypeMapType<Device::Type::kCpu, DataType::kBool>, bool>);

  RT_EXPECT(context, infini::rt::kDataTypeToSize.at(DataType::kComplex32) ==
                         std::size_t{4});
  RT_EXPECT(context, infini::rt::kDataTypeToDesc.at(DataType::kComplex32) ==
                         "complex32");
  RT_EXPECT(context, infini::rt::kStringToDataType.at("complex32") ==
                         DataType::kComplex32);

  RT_EXPECT(context, infini::rt::kDataTypeToSize.at(DataType::kComplex64) ==
                         std::size_t{8});
  RT_EXPECT(context, infini::rt::kDataTypeToDesc.at(DataType::kComplex64) ==
                         "complex64");
  RT_EXPECT(context, infini::rt::kStringToDataType.at("complex64") ==
                         DataType::kComplex64);

  RT_EXPECT(context, infini::rt::kDataTypeToSize.at(DataType::kComplex128) ==
                         std::size_t{16});
  RT_EXPECT(context, infini::rt::kDataTypeToDesc.at(DataType::kComplex128) ==
                         "complex128");
  RT_EXPECT(context, infini::rt::kStringToDataType.at("complex128") ==
                         DataType::kComplex128);
}

void TestTensorViewRanks(infini::rt::test::TestContext* context) {
  std::array<float, 512> data{};
  const Device cpu{Device::Type::kCpu};
  const std::array<std::size_t, 10> ranks{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  for (const std::size_t rank : ranks) {
    const std::vector<std::size_t> shape = MakeShape(rank);
    const std::vector<std::ptrdiff_t> strides = MakeContiguousStrides(shape);
    const TensorView tensor{data.data(), shape, DataType::kFloat32, cpu};
    const std::string rank_prefix = "Rank " + std::to_string(rank) + ": ";
    std::size_t expected_numel = 1;

    for (const std::size_t size : shape) {
      expected_numel *= size;
    }

    context->ExpectEqual(
        tensor.ndim(), rank,
        rank_prefix + "`TensorView` should preserve the tested rank.");
    context->ExpectEqual(
        tensor.shape(), shape,
        rank_prefix + "`TensorView` should preserve the complete shape.");
    context->ExpectEqual(
        tensor.strides(), strides,
        rank_prefix +
            "`TensorView` should generate complete contiguous strides.");
    context->ExpectEqual(
        tensor.numel(), expected_numel,
        rank_prefix + "`TensorView` should compute the element count.");

    if (rank > 0) {
      context->ExpectEqual(
          tensor.size(-1), shape.back(),
          rank_prefix + "Negative size access should preserve the last axis.");
      context->ExpectEqual(
          tensor.stride(-1), strides.back(),
          rank_prefix +
              "Negative stride access should preserve the last axis.");
    }

    context->Expect(
        tensor.IsContiguous(),
        rank_prefix + "`TensorView` should report contiguous metadata.");
  }
}

void TestTensorViewContiguity(infini::rt::test::TestContext* context) {
  const Device cpu{Device::Type::kCpu};
  constexpr auto dtype = DataType::kFloat32;
  constexpr auto max = std::numeric_limits<TensorView::Size>::max();

  const TensorView odd{nullptr, {2, 1, 3}, dtype, cpu, {3, -1, 1}};
  context->Expect(odd.IsContiguous(),
                  "A singleton axis should ignore its negative stride.");
  context->ExpectEqual(odd.strides(), TensorView::Strides{3, -1, 1},
                       "Odd ranks should preserve all strides.");

  const TensorView mismatch{nullptr, {0, 2}, dtype, cpu, {1}};
  context->Expect(!mismatch.IsContiguous(),
                  "A rank mismatch should take precedence over emptiness.");
  const TensorView empty{nullptr, {2, 0, 3}, dtype, cpu, {3, 0, -1}};
  context->Expect(empty.IsContiguous(),
                  "An empty outer axis should override an invalid stride.");

  const TensorView overflow{nullptr, {max, 2}, dtype, cpu, {2, 1}};
  context->Expect(!overflow.IsContiguous(),
                  "A nonempty stride product must fit in the size type.");
  const TensorView empty_overflow{
      nullptr, {2, 0, max, 2}, dtype, cpu, {0, 0, 2, 1}};
  context->Expect(empty_overflow.IsContiguous(),
                  "An empty outer axis should override product overflow.");
}

void TestTensorLikeValueAccessors(infini::rt::test::TestContext* context) {
  std::array<double, 6> data{};
  const VectorTensorLike tensor_like{data.data(),
                                     {2, 3},
                                     DataType::kFloat64,
                                     Device{Device::Type::kCpu, 1},
                                     {3, 1}};
  const TensorView tensor{tensor_like};

  RT_EXPECT(context,
            tensor.data() == static_cast<const void*>(tensor_like.data_value));
  RT_EXPECT(context, tensor.shape() == tensor_like.shape_value);
  RT_EXPECT(context, tensor.dtype() == tensor_like.dtype_value);
  RT_EXPECT(context, tensor.device() == tensor_like.device_value);
  RT_EXPECT(context, tensor.strides() == tensor_like.strides_value);
  RT_EXPECT(context, tensor.numel() == std::size_t{6});
  RT_EXPECT(context, tensor.IsContiguous());
  RT_EXPECT(context, tensor_like.data_call_count == std::size_t{1});
  RT_EXPECT(context, tensor_like.shape_call_count == std::size_t{1});
  RT_EXPECT(context, tensor_like.dtype_call_count == std::size_t{1});
  RT_EXPECT(context, tensor_like.device_call_count == std::size_t{1});
  RT_EXPECT(context, tensor_like.strides_call_count == std::size_t{1});
}

void TestTensorViewOperations(infini::rt::test::TestContext* context) {
  std::array<float, 6> data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::array<float, 6> equal_data{};
  const Device cpu{Device::Type::kCpu};
  const std::vector<std::size_t> shape{2, 3};
  const std::vector<std::ptrdiff_t> strides{3, 1};
  const TensorView tensor{data.data(), shape, DataType::kFloat32, cpu};

  RT_EXPECT(context, tensor.element_size() == std::size_t{4});
  RT_EXPECT(context, tensor.size(0) == std::size_t{2});
  RT_EXPECT(context, tensor.size(-1) == std::size_t{3});
  RT_EXPECT(context, tensor.stride(0) == std::ptrdiff_t{3});
  RT_EXPECT(context, tensor.stride(-1) == std::ptrdiff_t{1});

  const TensorView indexed = tensor[1];
  const TensorView negative_indexed = tensor[-1];
  const std::vector<std::size_t> indexed_shape{3};
  const std::vector<std::ptrdiff_t> indexed_strides{1};
  RT_EXPECT(context, indexed.shape() == indexed_shape);
  RT_EXPECT(context, indexed.strides() == indexed_strides);
  RT_EXPECT(context,
            indexed.data() == static_cast<const void*>(data.data() + 3));
  RT_EXPECT(context, negative_indexed.data() == indexed.data());

  const TensorView reverse_strided{data.data() + 3, shape, DataType::kFloat32,
                                   cpu, std::vector<std::ptrdiff_t>{-3, 1}};
  const TensorView reverse_indexed = reverse_strided[1];
  RT_EXPECT(context,
            reverse_indexed.data() == static_cast<const void*>(data.data()));

  const TensorView transposed = tensor.T();
  const std::vector<std::size_t> transposed_shape{3, 2};
  const std::vector<std::ptrdiff_t> transposed_strides{1, 3};
  RT_EXPECT(context, transposed.shape() == transposed_shape);
  RT_EXPECT(context, transposed.strides() == transposed_strides);
  RT_EXPECT(context, !transposed.IsContiguous());

  const TensorView equal_tensor{equal_data.data(), shape, DataType::kFloat32,
                                cpu, strides};
  const TensorView strided{data.data(), shape, DataType::kFloat32, cpu,
                           std::vector<std::ptrdiff_t>{4, 1}};
  RT_EXPECT(context, std::equal_to<TensorView>{}(tensor, equal_tensor));
  RT_EXPECT(context, !std::equal_to<TensorView>{}(tensor, strided));
  RT_EXPECT(context, std::hash<TensorView>{}(tensor) ==
                         std::hash<TensorView>{}(equal_tensor));
  RT_EXPECT(context, !strided.IsContiguous());

  const auto first_shape_view = tensor.shape();
  const auto second_shape_view = tensor.shape();
  const auto first_strides_view = tensor.strides();
  const auto second_strides_view = tensor.strides();
  RT_EXPECT(context, first_shape_view.data() == second_shape_view.data());
  RT_EXPECT(context, first_strides_view.data() == second_strides_view.data());

  const TensorView copied{tensor};
  RT_EXPECT(context, copied.shape().data() != tensor.shape().data());
  RT_EXPECT(context, copied.strides().data() != tensor.strides().data());

  TensorView::Shape owned_temporary_shape =
      TensorView{data.data(), shape}.shape();
  RT_EXPECT(context, owned_temporary_shape == shape);
}

void TestTensorViewHeapRepresentations(infini::rt::test::TestContext* context) {
  std::array<float, 512> data{};
  const Device cpu{Device::Type::kCpu};
  const TensorView::Shape shape{2, 2, 2, 2, 2, 2, 2, 2, 2};
  const TensorView::Strides strides{256, 128, 64, 32, 16, 8, 4, 2, 1};
  const TensorView combined{data.data(), shape, DataType::kFloat32, cpu,
                            strides};
  const TensorView split{data.data(),
                         TensorView::Shape{shape.begin(), shape.end()},
                         DataType::kFloat32, cpu,
                         TensorView::Strides{strides.begin(), strides.end()}};

  RT_EXPECT(context, split.ndim() == std::size_t{9});
  RT_EXPECT(context, split.size(8) == std::size_t{2});
  RT_EXPECT(context, split.stride(8) == std::ptrdiff_t{1});
  RT_EXPECT(context, split.numel() == std::size_t{512});

  RT_EXPECT(context, std::equal_to<TensorView>{}(combined, split));
  RT_EXPECT(context, std::hash<TensorView>{}(combined) ==
                         std::hash<TensorView>{}(split));

  const TensorView indexed = split[1];
  const std::vector<std::size_t> indexed_shape(8, 2);
  const std::vector<std::ptrdiff_t> indexed_strides{128, 64, 32, 16,
                                                    8,   4,  2,  1};
  RT_EXPECT(context, indexed.shape() == indexed_shape);
  RT_EXPECT(context, indexed.strides() == indexed_strides);
  RT_EXPECT(context,
            indexed.data() == static_cast<const void*>(data.data() + 256));

  const TensorView copied{split};
  RT_EXPECT(context, copied.shape() == shape);
  RT_EXPECT(context, copied.strides() == strides);

  TensorView split_move_source{
      data.data(), TensorView::Shape{shape.begin(), shape.end()},
      DataType::kFloat32, cpu,
      TensorView::Strides{strides.begin(), strides.end()}};
  TensorView moved{std::move(split_move_source)};
  RT_EXPECT(context, moved.shape() == shape);
  RT_EXPECT(context, moved.strides() == strides);

  TensorView::Strides owned_temporary_strides =
      TensorView{data.data(), shape}.strides();
  RT_EXPECT(context, owned_temporary_strides == strides);
}

}  // namespace

int main() {
  infini::rt::test::TestContext context;

  TestDevice(&context);
  TestDataType(&context);
  TestTensorViewRanks(&context);
  TestTensorViewContiguity(&context);
  TestTensorLikeValueAccessors(&context);
  TestTensorViewOperations(&context);
  TestTensorViewHeapRepresentations(&context);

  return context.ExitCode();
}

#include <infini/rt.h>
#include <infini/rt/tensor.h>

#include <array>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "allocation_counter.h"
#include "test_helper.h"

namespace {

using infini::rt::DataType;
using infini::rt::Device;
using infini::rt::TensorView;

struct VectorTensorLike {
  void* data_value;

  std::vector<std::size_t> shape_value;

  DataType dtype_value;

  Device device_value;

  std::vector<std::ptrdiff_t> strides_value;

  void* data() const { return data_value; }

  const std::vector<std::size_t>& shape() const { return shape_value; }

  DataType dtype() const { return dtype_value; }

  Device device() const { return device_value; }

  const std::vector<std::ptrdiff_t>& strides() const { return strides_value; }
};

using Context = infini::rt::test::TestContext;
constexpr auto f32 = DataType::kFloat32;

// Exercise each rank through the first heap allocation.
// Build labels and input metadata outside the measured region.
template <std::size_t... I>
void construction(Context& test, void* data, Device cpu,
                  std::index_sequence<I...>) {
  constexpr auto rank = sizeof...(I);
  constexpr std::size_t heap = rank > 8;
  const auto label = "rank " + std::to_string(rank) + " ";
  auto expect = [&](const char* name, std::size_t count, auto make) {
    const auto actual = CountAllocations(make);
    test.ExpectEqual(actual, count, label + name);
  };
  const TensorView::Shape shape{(static_cast<void>(I), 2)...};
  const TensorView::Strides strides{
      (TensorView::Stride{1} << (rank - 1 - I))...};
  const VectorTensorLike like{data,
                              {shape.begin(), shape.end()},
                              f32,
                              cpu,
                              {strides.begin(), strides.end()}};
  expect("lvalues", heap,
         [&] { return TensorView{data, shape, f32, cpu, strides}; });
  expect("rvalues", 2 * heap, [&] {
    return TensorView{data, TensorView::Shape{shape.begin(), shape.end()}, f32,
                      cpu, TensorView::Strides{strides.begin(), strides.end()}};
  });
  expect("initializer lists", heap, [&] {
    return TensorView{
        data, std::initializer_list<TensorView::Size>{shape[I]...}, f32, cpu,
        std::initializer_list<TensorView::Stride>{strides[I]...}};
  });
  expect("vector-backed tensor", heap, [&] { return TensorView{like}; });
  expect("default strides", heap,
         [&] { return TensorView{data, shape, f32, cpu}; });
  auto moved_shape = shape;
  auto moved_strides = strides;
  expect("moved metadata", 0, [&] {
    return TensorView{data, std::move(moved_shape), f32, cpu,
                      std::move(moved_strides)};
  });
  auto generated = shape;
  expect("moved shape", heap,
         [&] { return TensorView{data, std::move(generated), f32, cpu}; });

  const TensorView source{data, shape, f32, cpu, strides};
  if constexpr (rank == 8 || rank == 9) {
    expect("copy", heap, [&] { return TensorView{source}; });
    auto copy = source;
    expect("move", 0, [&] { return TensorView{std::move(copy)}; });
    expect("index into inline storage", 0, [&] { return source[0]; });
  }
  if constexpr (rank == 2) expect("transpose", 0, [&] { return source.T(); });
}

template <std::size_t... Ranks>
void all_ranks(Context& test, void* data, Device cpu,
               std::index_sequence<Ranks...>) {
  (construction(test, data, cpu, std::make_index_sequence<Ranks>{}), ...);
}

void defaults(Context& test, void* data, Device cpu) {
  const Device indexed{Device::Type::kCpu, 1};
  const TensorView::Shape shape{2, 3};
  const TensorView::Strides strides{3, 1};
  auto expect = [&](const char* name, DataType dtype, Device device,
                    auto make) {
    bool valid = false;
    auto count = CountAllocations([&] {
      auto t = make();
      valid = t.shape() == shape && t.strides() == strides &&
              t.dtype() == dtype && t.device() == device;
    });
    test.Expect(valid, name);
    test.ExpectEqual(count, 0u, std::string(name) + " allocated metadata");
  };
  expect("shape only", f32, cpu,
         [&] { return TensorView{data, TensorView::Shape{2, 3}}; });
  expect("explicit dtype", DataType::kFloat64, cpu, [&] {
    return TensorView{data, TensorView::Shape{2, 3}, DataType::kFloat64};
  });
  expect("explicit device", f32, indexed,
         [&] { return TensorView{data, TensorView::Shape{2, 3}, indexed}; });
}
}  // namespace

int main() {
  Context test;
  std::array<float, 512> data{};
  const Device cpu{Device::Type::kCpu};
  all_ranks(test, data.data(), cpu, std::make_index_sequence<10>{});
  defaults(test, data.data(), cpu);
  const TensorView src{data.data() + 4, {2, 3, 2}, f32, cpu, {6, -2, 1}};
  const TensorView dst{data.data() + 12, {2, 3, 2}, f32, cpu, {6, 2, 1}};
  infini::rt::Overlap result{};
  const auto count = CountAllocations([&] { result = overlap(dst, src); });
  test.ExpectEqual(count, 0u, "Overlap should borrow view metadata.");
  test.Expect(result == infini::rt::Overlap::No,
              "Adjacent ranges with a reversed axis should be disjoint.");
  return test.ExitCode();
}

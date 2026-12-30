#include <infini/rt/telemetry.h>

#include <iterator>

#include "telemetry/batch.h"
#include "test_helper.h"

namespace infini::rt::telemetry::detail {

namespace {

int free_reads = 0;

void Sample(const QueryContext& query, Device::Type expected) {
  if (query.device.type() != expected || query.device.index() != 1 ||
      query.device_count != 2)
    return;
  ReadBatch(query, [](MetricId id, MetricResult& out) {
    out.status = MetricStatus::kSuccess;
    out.type = ValueType::kUint64;
    if (id == MetricId::kMemoryFree) {
      ++free_reads;
      out.uint64_value = 25;
    } else if (id == MetricId::kMemoryTotal) {
      out.uint64_value = 100;
    } else if (id == MetricId::kMemoryUsedRatio) {
      out.type = ValueType::kDouble;
      out.double_value = 0.74;
    } else {
      out.status = MetricStatus::kPermissionDenied;
    }
  });
}

}  // namespace

void QueryCambricon(const QueryContext& q) {
  Sample(q, Device::Type::kCambricon);
}

void QueryAscend(const QueryContext& q) { Sample(q, Device::Type::kAscend); }

void QueryMetax(const QueryContext& q) { Sample(q, Device::Type::kMetax); }

void QueryMoore(const QueryContext& q) { Sample(q, Device::Type::kMoore); }

void QueryIluvatar(const QueryContext& q) {
  Sample(q, Device::Type::kIluvatar);
}

void QueryHygon(const QueryContext& q) { Sample(q, Device::Type::kHygon); }

}  // namespace infini::rt::telemetry::detail

int main() {
  using namespace infini::rt::telemetry;
  using infini::rt::Device;
  using Type = Device::Type;
  infini::rt::test::TestContext test;
  const MetricRequest requests[] = {
      {MetricId::kMemoryUsedRatio},  {MetricId::kMemoryFree},
      {MetricId::kMemoryFree},       {MetricId::kPowerUsage},
      {MetricId::kPcieTxThroughput}, {static_cast<MetricId>(0)}};
  constexpr auto count = std::size(requests);
  MetricResult results[count]{};
  for (auto type : {Type::kCambricon, Type::kAscend, Type::kMetax, Type::kMoore,
                    Type::kIluvatar, Type::kHygon}) {
    const Device device{type, 1};
    test.ExpectEqual(Query(device, requests, count, results),
                     QueryStatus::kSuccess, "The default query failed.");
    const bool needs_scope = type == Type::kAscend || type == Type::kIluvatar ||
                             type == Type::kHygon;
    test.ExpectEqual(
        results[0].status,
        needs_scope ? MetricStatus::kDeviceUnmappable : MetricStatus::kSuccess,
        "The default query returned an unexpected device scope status.");
    detail::free_reads = 0;
    QueryOptions options;
    options.whole_device_confirmed = true;
    test.ExpectEqual(
        QueryWithOptions(device, requests, count, results, options),
        QueryStatus::kSuccess, "The whole-device query failed.");
    test.ExpectEqual(results[0].status, MetricStatus::kSuccess,
                     "The query did not reach the expected adapter.");
    test.ExpectEqual(results[0].type, ValueType::kDouble,
                     "The memory usage ratio must be a double.");
    test.ExpectEqual(results[0].double_value,
                     type == Type::kAscend ? 0.74 : 0.75,
                     "Only Ascend should use the native capacity ratio.");
    test.Expect(results[1].uint64_value == 25 &&
                    results[2].uint64_value == 25 && detail::free_reads == 1,
                "Repeated requests must share a cached reading.");
    test.ExpectEqual(results[3].status, MetricStatus::kPermissionDenied,
                     "The query must preserve individual metric errors.");
    const bool throughput = type == Type::kIluvatar || type == Type::kMetax;
    test.ExpectEqual(results[4].status,
                     throughput ? MetricStatus::kPermissionDenied
                                : MetricStatus::kNotImplemented,
                     "PCIe throughput support must match the backend.");
    test.ExpectEqual(results[5].status, MetricStatus::kNotSupported,
                     "The query must preserve the unknown metric status.");
  }
  test.ExpectEqual(Query(Device{Type::kNvidia, 0}, requests, count, results),
                   QueryStatus::kSuccess,
                   "A missing adapter must still allow dispatch.");
  test.ExpectEqual(results[0].status, MetricStatus::kLibraryUnavailable,
                   "A missing SDK should only disable telemetry.");
  return test.ExitCode();
}

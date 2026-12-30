#ifndef INFINI_RT_TELEMETRY_BATCH_H_
#define INFINI_RT_TELEMETRY_BATCH_H_

#include <algorithm>
#include <array>
#include <cstdio>

#include "common.h"
#include "pcie_capacity.h"
#include "telemetry_backend.h"

namespace infini::rt::telemetry::detail {

struct Observation {
  MetricStatus status;

  std::uint64_t time_ns;

  std::int32_t error = 0;
};

// Each query owns a cache. One SDK call can populate several entries,
// including failures. Derived metrics and repeated requests reuse those same
// observations.
class Batch {
 public:
  void Read(std::size_t count, MetricResult* results) {
    for (std::size_t i = 0; i < count; ++i) {
      if (results[i].status == MetricStatus::kQueryFailed)
        results[i] = Get(results[i].id);
    }
  }

 protected:
  explicit Batch(bool derive_memory_ratio = true)
      : derive_memory_ratio_(derive_memory_ratio) {}

  ~Batch() = default;

  virtual void LoadRaw(MetricId id) = 0;

  void Uint(MetricId id, Observation sample, std::uint64_t value,
            std::uint64_t window_ns = 0) {
    auto& result = Record(id, sample);
    if (sample.status != MetricStatus::kSuccess) return;
    result.type = ValueType::kUint64;
    result.uint64_value = value;
    result.sampling_window_ns = window_ns;
  }

  void Double(MetricId id, Observation sample, double value,
              std::uint64_t window_ns = 0) {
    auto& result = Record(id, sample);
    if (sample.status != MetricStatus::kSuccess) return;
    result.type = ValueType::kDouble;
    result.double_value = value;
    result.sampling_window_ns = window_ns;
  }

  void String(MetricId id, Observation sample, const char* value) {
    auto& result = Record(id, sample);
    if (sample.status != MetricStatus::kSuccess) return;
    result.type = ValueType::kString;
    std::snprintf(result.string_value, sizeof(result.string_value), "%s",
                  value);
  }

  void Percent(MetricId id, Observation sample, unsigned value) {
    if (sample.status == MetricStatus::kSuccess && value > 100)
      sample.status = MetricStatus::kQueryFailed;
    Double(id, sample, value / 100.0);
  }

  void Memory(Observation sample, std::uint64_t total, std::uint64_t free) {
    if (sample.status == MetricStatus::kSuccess && (!total || free > total))
      sample.status = MetricStatus::kQueryFailed;
    Uint(MetricId::kMemoryTotal, sample, total);
    Uint(MetricId::kMemoryFree, sample, free);
  }

  MetricResult& Record(MetricId id, Observation sample) {
    auto& result = cache_[static_cast<std::size_t>(id)];
    result.id = id;
    result.status = sample.status;
    result.observation_time_ns = sample.time_ns;
    result.backend_error = sample.error;
    return result;
  }

 private:
  const MetricResult& Get(MetricId id) {
    auto& entry = cache_[static_cast<std::size_t>(id)];
    if (entry.id == id) return entry;
    switch (id) {
      case MetricId::kMemoryUsedRatio:
        if (derive_memory_ratio_)
          Derive(id, MetricId::kMemoryTotal, MetricId::kMemoryFree);
        else
          LoadRaw(id);
        break;
      case MetricId::kPcieLinkPayloadCapacity:
        Derive(id, MetricId::kPcieLinkGeneration, MetricId::kPcieLinkWidth);
        break;
      case MetricId::kPcieTxBandwidthRatio:
      case MetricId::kPcieRxBandwidthRatio:
        Derive(id,
               id == MetricId::kPcieTxBandwidthRatio
                   ? MetricId::kPcieTxThroughput
                   : MetricId::kPcieRxThroughput,
               MetricId::kPcieLinkPayloadCapacity);
        break;
      default:
        LoadRaw(id);
        break;
    }
    return entry;
  }

  void Derive(MetricId id, MetricId first, MetricId second) {
    const auto& left = Get(first);
    if (left.status != MetricStatus::kSuccess) {
      Record(id, {left.status, left.observation_time_ns, left.backend_error});
      return;
    }
    const auto& right = Get(second);
    if (right.status != MetricStatus::kSuccess) {
      Record(id,
             {right.status, right.observation_time_ns, right.backend_error});
      return;
    }
    const auto time =
        std::max(left.observation_time_ns, right.observation_time_ns);
    if (id == MetricId::kMemoryUsedRatio) {
      if (!left.uint64_value || right.uint64_value > left.uint64_value) {
        Record(id, {MetricStatus::kQueryFailed, time});
        return;
      }
      Double(id, {MetricStatus::kSuccess, time},
             static_cast<double>(left.uint64_value - right.uint64_value) /
                 left.uint64_value);
      return;
    }
    if (id == MetricId::kPcieLinkPayloadCapacity) {
      const auto generation = left.uint64_value;
      const auto lanes = right.uint64_value;
      std::uint64_t capacity = 0;
      if (!generation || !lanes || lanes > 32) {
        Record(id, {MetricStatus::kQueryFailed, time});
      } else if (generation > 5 ||
                 !PcieCapacity(static_cast<unsigned>(generation),
                               static_cast<unsigned>(lanes), &capacity)) {
        Record(id, {MetricStatus::kNotSupported, time});
      } else {
        Uint(id, {MetricStatus::kSuccess, time}, capacity);
      }
      return;
    }
    if (!right.uint64_value) {
      Record(id, {MetricStatus::kQueryFailed, time});
      return;
    }
    Double(id, {MetricStatus::kSuccess, time},
           static_cast<double>(left.uint64_value) / right.uint64_value,
           left.sampling_window_ns);
  }

  bool derive_memory_ratio_;

  std::array<MetricResult, kMetricCacheSize> cache_{};
};

// Keep SDK-specific grouped readings on the caller's stack. Only Ascend
// supplies a native capacity ratio independent of the total/free counters.
template <typename Reader>
void ReadBatch(const QueryContext& query, Reader read) {
  class RawBatch final : public Batch {
   public:
    RawBatch(Reader& reader, bool derive_ratio)
        : Batch(derive_ratio), reader_(reader) {}

   private:
    void LoadRaw(MetricId id) override {
      auto& result = Record(id, {MetricStatus::kNotSupported, 0});
      reader_(id, result);
    }

    Reader& reader_;
  };

  RawBatch batch(read, query.device.type() != Device::Type::kAscend);
  batch.Read(query.count, query.results);
}

}  // namespace infini::rt::telemetry::detail

#endif

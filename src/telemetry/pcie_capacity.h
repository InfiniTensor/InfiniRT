#ifndef INFINI_RT_TELEMETRY_PCIE_CAPACITY_H_
#define INFINI_RT_TELEMETRY_PCIE_CAPACITY_H_
#include <cstdint>
namespace infini::rt::telemetry::detail {
// One direction after line encoding; excludes protocol overhead. PCIe 6+ is
// deliberately omitted because its FLIT/FEC accounting differs.
inline bool PcieCapacity(unsigned generation, unsigned lanes,
                         std::uint64_t* bytes_per_second) {
  constexpr std::uint64_t rates[] = {0,
                                     2500000000ULL,
                                     5000000000ULL,
                                     8000000000ULL,
                                     16000000000ULL,
                                     32000000000ULL};
  if (!generation || generation >= sizeof(rates) / sizeof(rates[0]) || !lanes ||
      lanes > 32)
    return false;
  const std::uint64_t numerator = generation <= 2 ? 8 : 128;
  const std::uint64_t denominator = generation <= 2 ? 10 : 130;
  *bytes_per_second = rates[generation] * numerator * lanes / (denominator * 8);
  return true;
}
}  // namespace infini::rt::telemetry::detail
#endif

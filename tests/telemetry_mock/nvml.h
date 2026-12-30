#pragma once

using nvmlDevice_t = int*;

enum nvmlReturn_t {
  NVML_SUCCESS,
  NVML_ERROR_NOT_SUPPORTED,
  NVML_ERROR_FUNCTION_NOT_FOUND,
  NVML_ERROR_NO_PERMISSION,
  NVML_ERROR_LIBRARY_NOT_FOUND
};

enum nvmlClockType_t { NVML_CLOCK_SM, NVML_CLOCK_MEM };

enum nvmlTemperatureSensors_t { NVML_TEMPERATURE_GPU };

enum nvmlPcieUtilCounter_t { NVML_PCIE_UTIL_TX_BYTES, NVML_PCIE_UTIL_RX_BYTES };

enum nvmlGpuVirtualizationMode_t {
  NVML_GPU_VIRTUALIZATION_MODE_NONE,
  NVML_GPU_VIRTUALIZATION_MODE_PASSTHROUGH,
  NVML_GPU_VIRTUALIZATION_MODE_VGPU
};

struct nvmlMemory_t {
  unsigned long long total;

  unsigned long long free;
};

struct nvmlUtilization_t {
  unsigned gpu;

  unsigned memory;
};

nvmlReturn_t nvmlInit_v2();

nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char*, nvmlDevice_t*);

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t, char*, unsigned);

nvmlReturn_t nvmlDeviceGetMigMode(nvmlDevice_t, unsigned*, unsigned*);

nvmlReturn_t nvmlDeviceGetVirtualizationMode(nvmlDevice_t,
                                             nvmlGpuVirtualizationMode_t*);

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t, char*, unsigned);

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t, nvmlMemory_t*);

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t, nvmlUtilization_t*);

nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t, nvmlClockType_t, unsigned*);

nvmlReturn_t nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t, unsigned*);

nvmlReturn_t nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t, unsigned*);

nvmlReturn_t nvmlDeviceGetPcieThroughput(nvmlDevice_t, nvmlPcieUtilCounter_t,
                                         unsigned*);

nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t, unsigned*);

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t, nvmlTemperatureSensors_t,
                                      unsigned*);

nvmlReturn_t nvmlDeviceGetPowerManagementLimit(nvmlDevice_t, unsigned*);

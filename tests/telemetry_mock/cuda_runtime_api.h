#pragma once

struct cudaDeviceProp {
  struct {
    char bytes[16];
  } uuid;
};

constexpr int cudaSuccess = 0;

int cudaGetDeviceProperties(cudaDeviceProp*, int);

int cudaDeviceGetPCIBusId(char*, int, int);

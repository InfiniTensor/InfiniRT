#include <infinirt.h>
#include <stdio.h>
#include <string.h>
#define REQUIRE(expr)                                           \
  do {                                                          \
    if (!(expr)) {                                              \
      fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); \
      return 1;                                                 \
    }                                                           \
  } while (0)
#define OK(expr) REQUIRE((expr) == INFINI_STATUS_SUCCESS)

int main(void) {
  int counts[INFINI_DEVICE_TYPE_COUNT + 1] = {0};
  counts[INFINI_DEVICE_TYPE_COUNT] = 99;
  infiniDevice_t d;
  int id, n;
  OK(infinirtInit());
  OK(infinirtGetAllDeviceCount(counts));
  REQUIRE(counts[INFINI_DEVICE_TYPE_COUNT] == 99);
  REQUIRE(infinirtGetDevice(NULL, NULL) == INFINI_STATUS_NULL_POINTER);
  REQUIRE(infinirtGetAllDeviceCount(NULL) == INFINI_STATUS_NULL_POINTER);
  REQUIRE(infinirtGetDeviceResourceSnapshot(INFINI_DEVICE_CPU, 0, NULL) ==
          INFINI_STATUS_NULL_POINTER);
  OK(infinirtGetDevice(&d, &id));
  REQUIRE(d == INFINI_DEVICE_CPU && id == 0);
  printf("ABI %zu %zu %zu %zu %zu %zu\n", sizeof(infiniDevice_t),
         sizeof(infiniStatus_t), sizeof(infinirtStream_t),
         sizeof(infinirtEventStatus_t),
         sizeof(infinirtDeviceResourceSnapshot_t),
         offsetof(infinirtDeviceResourceSnapshot_t, communication_bytes));
  for (int i = 0; i < INFINI_DEVICE_TYPE_COUNT; i++) {
    OK(infinirtGetDeviceCount((infiniDevice_t)i, &n));
    REQUIRE(n == counts[i]);
    printf("%d ", n);
  }
  puts("");
  for (int i = 0; i <= 1; ++i) {
    if (!counts[i]) continue;
    OK(infinirtSetDevice((infiniDevice_t)i, 0));
    OK(infinirtGetDevice(&d, NULL));
    OK(infinirtGetDevice(NULL, &id));
    REQUIRE(d == (infiniDevice_t)i && id == 0);
#ifndef _WIN32
    size_t free_bytes, total;
    infinirtDeviceResourceSnapshot_t snap;
    OK(infinirtGetMemInfo(d, 0, &free_bytes, &total));
    OK(infinirtGetDeviceResourceSnapshot(d, 0, &snap));
    REQUIRE(total && snap.total_bytes == total &&
            snap.used_bytes == total - snap.free_bytes);
    REQUIRE(snap.valid_fields & INFINIRT_RESOURCE_FIELD_MEMORY_CAPACITY);
    printf("snapshot %d %llu %llu\n", i, (unsigned long long)snap.valid_fields,
           (unsigned long long)snap.estimated_fields);
#endif
    void *s, *start, *end, *fence, *p, *q, *h;
    OK(infinirtStreamCreate(&s));
    OK(infinirtStreamSynchronize(NULL));
    OK(infinirtEventCreate(&start));
    OK(infinirtEventCreateWithFlags(&end, INFINIRT_EVENT_BLOCKING_SYNC));
    OK(infinirtEventCreateWithFlags(&fence, INFINIRT_EVENT_DISABLE_TIMING));
    OK(infinirtMallocHost(&h, 4096));
    OK(infinirtMalloc(&p, 4096));
    OK(infinirtMallocAsync(&q, 4096, s));
    OK(infinirtMemset(p, 0, 4096));
    memset(h, 42, 4096);
    OK(infinirtMemcpy(p, h, 4096, INFINIRT_MEMCPY_H2D));
    OK(infinirtEventRecord(start, s));
    OK(infinirtMemcpyAsync(q, p, 4096, INFINIRT_MEMCPY_D2D, s));
    OK(infinirtEventRecord(fence, s));
    infinirtEventStatus_t status;
    OK(infinirtEventQuery(fence, &status));
    REQUIRE(status == INFINIRT_EVENT_COMPLETE ||
            status == INFINIRT_EVENT_NOT_READY);
    REQUIRE(infinirtStreamWaitEvent(s, fence) ==
            (i ? INFINI_STATUS_SUCCESS : INFINI_STATUS_NOT_IMPLEMENTED));
    OK(infinirtEventRecord(end, s));
    OK(infinirtEventSynchronize(end));
    OK(infinirtEventQuery(fence, &status));
    REQUIRE(status == INFINIRT_EVENT_COMPLETE);
    float ms;
    OK(infinirtEventElapsedTime(&ms, start, end));
    REQUIRE(ms >= 0);
    OK(infinirtMemcpy(h, q, 4096, INFINIRT_MEMCPY_D2H));
    for (int j = 0; j < 4096; ++j) REQUIRE(((unsigned char *)h)[j] == 42);
    if (!i) {
      REQUIRE(
          infinirtStreamBeginCapture(s, INFINIRT_STREAM_CAPTURE_MODE_GLOBAL) ==
          INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED);
      OK(infinirtMemsetAsync(q, 11, 4096, s));
    } else {
      void *graph, *exec;
      OK(infinirtStreamBeginCapture(s,
                                    INFINIRT_STREAM_CAPTURE_MODE_THREAD_LOCAL));
      OK(infinirtMemsetAsync(q, 11, 4096, s));
      OK(infinirtStreamEndCapture(s, &graph));
      OK(infinirtGraphInstantiate(&exec, graph, NULL, NULL, 0));
      for (int k = 0; k < 5; ++k) OK(infinirtGraphLuanch(exec, s));
      OK(infinirtStreamSynchronize(s));
      OK(infinirtGraphExecDestroy(exec));
      OK(infinirtGraphDestroy(graph));
    }
    OK(infinirtMemcpyAsync(h, q, 4096, INFINIRT_MEMCPY_D2H, s));
    OK(infinirtFreeAsync(q, s));
    OK(infinirtDeviceSynchronize());
    for (int j = 0; j < 4096; ++j) REQUIRE(((unsigned char *)h)[j] == 11);
    OK(infinirtFreeHost(h));
    OK(infinirtFree(p));
    OK(infinirtEventDestroy(start));
    OK(infinirtEventDestroy(end));
    OK(infinirtEventDestroy(fence));
    OK(infinirtStreamDestroy(s));
  }
  puts("legacy PASS");
}

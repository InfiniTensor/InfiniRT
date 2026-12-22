// Compile this file once with InfiniCore 1ab85ef headers and library.
#include <infinirt.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

void check(infiniStatus_t status) {
  if(status!=INFINI_STATUS_SUCCESS) throw std::runtime_error("legacy status");
}
int main() {
  check(infinirtInit());
  check(infinirtSetDevice(INFINI_DEVICE_NVIDIA,0));
  void *stream,*x,*y,*event;
  check(infinirtStreamCreate(&stream));
  check(infinirtMalloc(&x,4096));
  check(infinirtMalloc(&y,4096));
  check(infinirtMemset(x,42,4096));
  check(infinirtEventCreate(&event));
  check(infinirtEventRecord(event,stream));
  check(infinirtEventSynchronize(event));
  auto loop=[&](int n){
    for(int i=0;i<n;++i){
      infinirtEventStatus_t state;
      check(infinirtEventQuery(event,&state));
      if(state!=INFINIRT_EVENT_COMPLETE) throw std::runtime_error("unexpected state");
      check(infinirtMemcpyAsync(y,x,4096,INFINIRT_MEMCPY_D2D,stream));
    }
    check(infinirtStreamSynchronize(stream));
  };
  loop(4096);
  auto begin=std::chrono::steady_clock::now();
  loop(500000);
  auto end=std::chrono::steady_clock::now();
  unsigned char host[4096];
  check(infinirtMemcpy(host,y,4096,INFINIRT_MEMCPY_D2H));
  for(auto value:host) if(value!=42) return 1;
  check(infinirtEventDestroy(event));check(infinirtFree(x));
  check(infinirtFree(y));check(infinirtStreamDestroy(stream));
  std::printf("RESULT %.9f 0 0 0\n",std::chrono::duration<double,std::micro>(end-begin).count()/500000);
}

#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

namespace infini::rt::hygon {
// Uncached peer mailboxes need system-visible atomics, not the normal pool.
class PeerMemory {
 public:
  PeerMemory() = default;
  PeerMemory(const PeerMemory&) = delete;
  PeerMemory& operator=(const PeerMemory&) = delete;

  bool Allocate(int ordinal, int peers, std::size_t bytes) {
    int current = -1, visible = 0;
    if (hipGetDeviceCount(&visible) != hipSuccess || visible != peers)
      return false;
    if (ptr_ || hipGetDevice(&current) != hipSuccess || current != ordinal)
      return false;
    ordinal_ = ordinal;
    for (int j = 0; j < peers; ++j) {
      if (j == ordinal) continue;
      int access = 0;
      if (hipDeviceCanAccessPeer(&access, ordinal, j) != hipSuccess || !access)
        return false;
      auto status = hipDeviceEnablePeerAccess(j, 0);
      if (status == hipErrorPeerAccessAlreadyEnabled)
        (void)hipGetLastError();
      else if (status != hipSuccess)
        return false;
    }
    return hipExtMallocWithFlags(&ptr_, bytes, hipDeviceMallocUncached) ==
               hipSuccess &&
           hipMemset(ptr_, 0, bytes) == hipSuccess &&
           hipDeviceSynchronize() == hipSuccess;
  }
  void* data() const { return ptr_; }
  ~PeerMemory() {
    int saved = -1;
    if (ptr_ && hipGetDevice(&saved) == hipSuccess &&
        hipSetDevice(ordinal_) == hipSuccess) {
      (void)hipFree(ptr_);
      (void)hipSetDevice(saved);
    }
  }

 private:
  int ordinal_ = -1;
  void* ptr_ = nullptr;
};
}  // namespace infini::rt::hygon

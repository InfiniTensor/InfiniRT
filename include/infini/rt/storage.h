#pragma once
#include <infini/rt.h>

#include <memory>
#include <stdexcept>

namespace infini::rt {
enum class Access { ReadOnly, ReadWrite };
enum class MemoryKind { Host, Device, PinnedHost };

// One identity per import/allocation. Derive subregions from the original
// Storage to preserve identity even when a framework replaces its binding.
class Storage {
 public:
  static Storage allocate(Device, std::size_t bytes);
  static Storage import(Device, void* base, std::size_t capacity,
                        std::shared_ptr<void> owner, MemoryKind,
                        Access = Access::ReadWrite);
  // Order an access on the original allocation before submitting its work.
  void record_stream(runtime::Stream, Access = Access::ReadOnly) const;
  Storage region(std::size_t offset, std::size_t bytes) const;
  Device device() const { return device_; }
  MemoryKind kind() const { return kind_; }
  Access access() const { return access_; }
  const void* data() const& { return base_; }
  const void* data() const&& = delete;
  void* mutable_data() & {
    if (!valid() || access_ != Access::ReadWrite)
      throw std::invalid_argument("storage is not writable");
    return base_;
  }
  std::size_t capacity() const { return bytes_; }
  // Regions retain the full allocation even when their visible extent shrinks.
  std::size_t retained_bytes() const { return retained_bytes_; }
  bool valid() const noexcept { return owner_.use_count() != 0; }
  std::uint64_t id() const { return id_; }
  std::shared_ptr<void> retain() const { return owner_; }

 private:
  friend class Tensor;
  void order_default(runtime::Stream, Access) const;
  friend class MultiStreamMemoryPool;
  Storage(Device, void*, std::size_t, std::shared_ptr<void>, MemoryKind,
          Access);
  Device device_;
  void* base_;
  std::size_t bytes_;
  std::size_t retained_bytes_;
  std::shared_ptr<void> owner_;
  MemoryKind kind_;
  Access access_;
  std::uint64_t id_;
};

class Allocator {
 public:
  virtual ~Allocator() = default;
  virtual Storage allocate(Device, std::size_t bytes) = 0;
};

// Optional capability. The ordinary Allocator ABI remains stream independent.
// ExecutionContext checks this binding before requesting a workspace.
class StreamBoundAllocator : public Allocator {
 public:
  virtual runtime::Stream allocation_stream() const noexcept = 0;
};
}  // namespace infini::rt

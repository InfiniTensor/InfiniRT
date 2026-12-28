# InfiniRT 内存分配入门

如果已有一段使用 cudaMalloc 的代码，先用 `runtime::Malloc` 和 `runtime::Free`。同一条流上反复申请临时区时，可以把流绑定一次。只有需要手动控制策略、对齐或额度时才需要配置管理器。

## 1. 我要一块内存，用完自己释放

```cpp
#include <infini/rt.h>

namespace rt = infini::rt::runtime;

int main() {
  if (rt::SetDevice(0) != rt::kSuccess) return 1;
  float* p = nullptr;
  const auto bytes = 1024 * sizeof(float);
  if (rt::Malloc(&p, bytes) != rt::kSuccess) return 2;

  auto status = rt::Memset(p, 0, bytes);
  auto released = rt::Free(p);
  return status == rt::kSuccess && released == rt::kSuccess ? 0 : 3;
}
```

- `SetDevice` 是当前线程的设备选择。同一设备和上下文中可以设置一次。单加速后端构建初始选择该后端，纯 CPU 构建初始选择 CPU。
- `float*`、`std::uint8_t*` 和原有的 `void*` 均可用。长度总是**字节数**。分配不会初始化数据或构造 C++ 对象。设备地址不能直接在主机解引用。
- 五个验证过的加速后端默认可以共用 Arena。首次分配时由 RT 建池。普通调用方无需创建 manager、注册框架或初始化池。CPU 的原始接口默认使用原生分配。
- 用原接口归还首地址。不要交给厂商 free、另一个客户端，也不要手工释放 Tensor 的 `data()`。池中释放的空间可再次分配，驱动看到的预留量不一定立即下降。
- 池化的同步 `Free` 无法从一个地址知道哪些流还在使用它，会同步设备。若这是频繁执行的路径，优先考虑下面两种方式。

[完整的数据往返示例](../examples/basic_runtime.cc) · [构建和安装](getting-started.md)

## 2. 我已有执行流，分配和释放都排在这条流上

```cpp
#include <infini/rt.h>
namespace rt = infini::rt::runtime;

rt::Error submit(rt::Stream stream) {
  float* p = nullptr;
  constexpr std::size_t bytes = 1024 * sizeof(float);
  auto status = rt::MallocAsync(&p, bytes, stream);
  if (status != rt::kSuccess) return status;

  auto work = rt::MemsetAsync(p, 0, bytes, stream);
  auto release = rt::FreeAsync(p, stream);
  return release == rt::kSuccess ? work : release;
}
```

使用设备上显式创建的流。该例假设执行环境正常，若释放失败，生产调用方还应保留指针和错误状态以处理未确认的操作。异步接口返回成功表示提交成功。跨流使用裸地址时，先从生产流向读流建立依赖，再让释放流等待所有使用者完成。不能指望 RT 猜出上层把地址传给了哪条流。CPU 或不支持异步分配的环境使用第一种方式。

## 3. 我在写框架，需要反复申请工作区或创建 Tensor

把下面的初始化放在框架执行上下文中。一个 client 对应一条借用流，可重复使用。

```cpp
#include <infini/rt/memory_manager.h>
namespace rt = infini::rt;

void run(rt::Device device, rt::runtime::Stream stream) {
  rt::MemoryManager memory(device);
  {
    auto client = memory.bind(stream);
    auto scratch = client.allocate(4096);
    auto x = client.empty({{32, 32}, rt::DataType::kFloat32, {}});
    auto y = x.transpose(0, 1);
    // Submit work on stream using scratch.mutable_data() and y.view().
  }  // 最后一个拥有者离开作用域后，由原策略安排回收。
  memory.retire_stream(stream);  // 仅在结束使用这条流时调用。
}
```

在同一条流上，申请和回收顺序已经确定，RT 能直接复用该流的空闲块。对接必须成对调用的回调时，使用 `auto* p = client.allocate_raw(bytes)` 和 `client.release(p)`。如果只需要自动释放，选 `client.allocate(bytes)`，它返回 Storage。使用 Tensor 时直接选 `client.empty(layout)`，无需先分配 Storage。不要在每个算子结束时退役流。

多个框架只要加载同一份 RT、使用同一设备及原生上下文并选择兼容的 Arena 配置，就可以从同一预留区分配。无需共享同一个 client。独立的 Direct、OnDemand 和自定义策略仍然通过原管理器归还。

## 4. 同一份数据在多条流之间交接

只用 Tensor 时可以省掉管理器。以下两种创建方式任选一种，后续读写代码相同。

```cpp
auto x = infini::rt::Tensor::empty(device, layout);  // 设备默认策略
auto y = client.empty(layout);                     // 复用已绑定的流
```

默认创建的 Tensor 第一次显式指定流时才记录访问。第一次写也要使用带流入口。已绑定流的 client 可以在原流第一次写时省略流参数。不要从临时 Storage 借用指针，先保存 `auto s = client.allocate(bytes)`，再取 `s.data()`。

只在读写阶段切换时登记。以下三行分别表示三个实际提交点。

```cpp
auto* first = x.mutable_data(a);    // 在绑定流 a 上提交写入
const auto* input = x.data(b);     // 上一写入已提交，在 b 上提交读取
auto* next = x.mutable_data(a);    // 读取已提交，在 a 上提交下一次写入
```

同一读阶段可以有多个读流。下次写入前，所有读者都必须已提交。不同线程需要协调提交顺序。上述访问针对整个分配，包括其子视图，适用于默认创建和内置客户端创建的 Tensor。默认创建不借用固定流，使用期间请保持所有登记流有效，直到最后一个别名释放并排空相关队列。频繁创建工作区时优先用 client，以便同流快速回收。无参 `data()` 不建立依赖。对 Storage 使用 `record_stream`。外部地址和不支持跨流的自定义策略要由上层显式管理依赖。

## 5. 复制和工作区

```cpp
#include <infini/rt/execution.h>
namespace rt = infini::rt;

void consume(rt::MemoryClient& dst, const rt::Tensor& input) {
  auto exec = rt::ExecutionContext::on(dst);
  auto scratch = exec.workspace(4096);
  auto x = input.clone(dst);       // 独立分配，源和目标都按流交接
  auto y = x.transpose(0, 1);      // 二维示例，保留 stride
  auto z = y.contiguous(dst);      // 需要时才物化
  x.copy_from(input, dst);         // 也可传原生流
}
```

示例假设输入是同设备矩阵，所有生产任务已经提交。实际复制会等待已登记的依赖并阻塞到传输完成，无需再手动登记一次。未登记的裸指针操作及外部导入仍要由调用者先保证就绪。用于复制的流与其他登记流一样，需要保持有效。图捕获时请使用预分配的固定地址和可捕获的算子。

同设备的 `to` 和已连续的 `contiguous` 直接共享原存储，传入另一个 client 不会转移计费。切换内存策略或要求独立副本时使用 `clone`。单流池持有自己的流，只能在其本流使用带流访问和复制。池负责销毁自己的流，调用者不要手动退役或销毁它。

`exec` 按值保存 client 绑定。需要队列或图时使用 `auto ctx = exec.borrow()`，让 exec 在原地址一直存活到队列和图释放。高层只需要显式管理自己创建的原生流。使用 `Storage::region` 和 `Tensor::bind` 传递子区间，`x.byte_offset(root)` 计算相对祖先存储的偏移。若已经传递了偏移后的数据指针，不要再次叠加偏移。

## 6. 何时配置内存策略

| 需求 | 选择 |
| --- | --- |
| 现有裸地址代码直接迁入 | 保持默认配置，使用 Malloc 和 Free |
| 控制默认 Arena 容量 | 首次使用前设置 `INFINIRT_ARENA_BYTES`，单位字节 |
| 进程默认走其他策略 | 首次使用前设置 `INFINIRT_MEMORY_POLICY=direct` 或 `on_demand` |
| 只有部分框架要独立策略、特殊对齐或额度 | 显式配置 `MemoryManager`，其选项独立于环境默认值 |
| 多框架共用同一个对齐要求 | 宿主在首次分配前配置 Arena，后续客户端加入兼容配置。视图有偏移时复查实际指针对齐 |
| 捕获和回放图 | 预分配固定地址，由图持有对应 Storage。捕获期间不调用裸分配接口 |

排查配置时使用 `MemoryManager::default_policy(device.type())` 查询普通 Tensor 与 Malloc 的默认策略。显式管理器的 `policy()` 对自定义策略返回空值，`supports_stream_handoff()` 表示策略是否实现跨流交接，`alignment_bytes()` 与 `stats()` 可查看对齐和预留量。诊断查询不需要放在每次分配前。

默认 Arena 在首次使用时取设备总显存的 90% 和当时空闲显存的 95% 中较小的值，再扣除必要的对齐开销。已有其他任务时可能低于总量的 90%。例如总显存为 80 GiB、空闲 78 GiB 时，目标是 72 GiB。空闲 60 GiB 时，目标是 57 GiB。

显式设置 `free_percent` 为 1 到 100 时，改按空闲显存的百分比计算。默认值 0 表示自动。指定字节容量可以覆盖比例，仍须遵守设备预算和 `reserve_bytes`。CPU 池默认容量保持 64 MiB。

新旧调用方混用时，先升级共享运行库。旧版 `MemoryManager(device)` 会把 80 当作默认比例传入。若其余选项都为默认值，这与手写 `free_percent = 80` 无法区分，两者均可加入已有的自动 Arena。容量由首个创建者决定，后续加入不会扩容或另建池。需要指定 80% 时请在其他调用方之前创建池。若回退到不支持自动比例的旧运行库，请同时回退调用方。

旧接口 `ReusableMemoryPool(device)` 默认加入共享 Arena。个别调用方需要独立的本地缓存时，可以使用 `ReusableMemoryPool(device, MemoryPoolPolicy::OnDemand)`。Direct 会在释放未固定的块后归还原生分配，不能依赖它在图捕获期间复用已释放的预热块。进程级策略环境变量也会影响新接口。

显式管理器与默认接口只有在都选用兼容 Arena 时才共享。销毁用户原生上下文前，完成在途任务、归还所有地址并释放持有者，按需退役借用流，调用 `runtime::ReleaseMemoryPool()` 释放原始接口保留的池引用。

[默认策略和原始接口](api/runtime.md#memory-functions) · [托管接口和自定义策略](api/managed.md#sharing-memory-across-frameworks) · [InfiniOps 接入](infiniops-handoff.md)

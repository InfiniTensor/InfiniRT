# InfiniOps 接入 InfiniRT

面向 InfiniOps-next 的算子、调度和框架适配开发者。目标是让上层在同一个运行时中分配、借用和调度 Tensor。保留现有算子签名和 provider SDK，先在调用入口接入持有存储的对象。

## 1. 接入边界

| 层次 | 持有的对象 | 责任 |
| --- | --- | --- |
| 框架或调度器 | `rt::MemoryManager`、每条流的 `MemoryClient`、`rt::Tensor` | 选择设备、策略和流，控制读写阶段，持有输出和图所需资源 |
| InfiniOps 调用入口 | `ops::Context`、输入输出的借用描述符 | 校验权限、布局、别名、设备和契约，选择实现，申请工作区 |
| 算子实现 | `ops::Tensor`、工作区地址、执行流 | 按约定的 stride 读写，在约定的流上提交，遵守捕获限制 |
| InfiniRT | `Storage`、流依赖、完成点和图 | 分配、回收、视图变换、保活、同步和异常诊断 |

`infini/ops/runtime.h` 将 `ops::Tensor` 定义为 `rt::TensorView`。保留这个别名。把 `rt::Tensor` 用在需要拥有数据的地方。算子生成的 Args 可以按值复制描述符，但不能延长存储寿命。计划缓存可保存设备、类型、尺寸和步长。每次调用都要重新绑定地址，除非图契约明确固定地址。

依赖方向为框架 → InfiniOps → InfiniRT → 厂商 SDK。生产构建使用 `find_package(InfiniRT CONFIG REQUIRED)` 和 `InfiniRT::infinirt`。所有参与方使用同一份运行库、后端配置、兼容的编译器和标准库 ABI。避免每个插件静态带一份池。RT 不链接 Ops，也不调用 legacy。下面的测试是独立消费工程。

## 2. 从 empty 和 transpose 开始

```cpp
#include <infini/ops/contracts/add.h>
#include <infini/rt/memory_manager.h>

namespace rt = infini::rt;
namespace ops = infini::ops;

rt::Tensor add_transposed(ops::Context& ctx, rt::MemoryClient& client,
                          const rt::Tensor& x, const rt::Tensor& bias) {
  // 前置条件为同一条流、float32 矩阵和可广播到转置结果的 bias。
  auto y = x.transpose(0, 1);
  auto out = client.empty({{y.shape()[0], y.shape()[1]}, y.dtype(), {}});
  out.require(rt::Access::ReadWrite);
  ops::functional::add(ctx, y.view(), bias.view(), out.view());
  return out;
}
```

该例要求调用者已安排输入依赖并在设备工作完成前保留输入。实际实现先校验维数、类型、设备和输出形状。调用者提供 `out` 时，对原对象检查写权限和重叠，严禁替换其存储。任何写入都先通过受检接口。单独持有 `const TensorView&` 只能表达借用，不能判断底层是否只读。

| 上层语义 | 推荐实现 | 分配和拷贝规则 |
| --- | --- | --- |
| empty / empty_strided | `client.empty({shape, dtype, strides})` | strides 为空时按连续布局分配，内容未初始化。拒绝内部重叠或不能证明可写的输出 |
| transpose / permute | `x.transpose(a,b)` / `x.permute(axes)` | 交换或重排 shape 和元素步长。共享 Storage。矩阵专用的 `view().T()` 只返回借用描述符 |
| narrow / slice / squeeze / unsqueeze | 对应的 Tensor 方法 | 只改元数据，slice 使用起点、长度和正步长 |
| expand / broadcast | `x.broadcast_to(shape)` | 扩展维度可出现零步长，按只读输入处理 |
| view / reshape | `x.reshape_view(shape)` | 可表达就共享，否则报错。允许拷贝的 reshape 在上层显式选择物化 |
| contiguous / clone | `x.contiguous(client)` / `x.clone(client)` | 前者在连续时共享，后者产生独立副本。RT 拷贝为阻塞路径 |
| copy / transpose.out | 先匹配输出契约，再选择 provider 或 `out.copy_from(src, stream)` | 独立输出必须写入。RT 要求相同形状、类型和受支持的设备路径，完全相同的视图可跳过 |
| zeros / ones / full / cast | 分配输出后交给 Ops 的 fill 或转换实现 | 不假定任意标量都能按字节填充。RT 不隐式改变 dtype |

### 对 stride 和拷贝的约定

连续的 `[2,3]` 矩阵步长为 `[3,1]`。交换轴后是 `[3,2]` 和 `[1,3]`，存储和首元素地址不变。支持该布局的算子直接使用视图。只有调用者要求连续、指定独立输出或选中的算法需要时才物化。选择 provider 时优先评估能否直接消费布局，避免在所有算子入口无条件调用 contiguous。行为可对照 [PyTorch transpose](https://docs.pytorch.org/docs/2.16/generated/torch.transpose.html) 和 [contiguous](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.contiguous.html)。

- `data()` 已指向逻辑原点，不能再次加 `byte_offset()`。步长单位为元素，偏移和容量单位为字节。带孔或负步长时不能把 `[data(), data()+nbytes())` 当成物理覆盖区。
- 使用 `inspect_layout` 和 `overlap` 做布局及区间检查。按契约区分完全一致、部分重叠和不能证明不相交。负步长只交给支持有符号寻址的实现。遇到不支持的格式、对齐或维数应返回不支持，不能把负值转成无符号数。检查子视图实际地址的对齐。
- 当前 `contracts/movement/copy.json` 允许输入广播、完全同视图跳过，并按上下文流完成。先按契约检查别名和可广播性。需要异步、捕获、广播或高性能转置时优先用 Ops 实现。RT 的通用回退按共同连续段逐段传输，最坏每元素一次。阻塞回退只用于输入就绪且允许同步的场景。
- 自动微分、版本计数、框架对象、调度和内核选择留在上层。只有 RT 管理且双方都支持的设备、布局和生命周期才承诺零拷贝。外部地址导入必须提供真实 owner，导入本身不能补齐流依赖。

## 3. 内存和工作区

同一 RT 实例、设备和原生上下文中，Arena 共享保留区。由宿主统一选择容量与对齐。不同框架可以各自绑定客户端并独立记账。Direct、OnDemand 和自定义策略按管理器隔离。更换管理器只影响后续分配，已有 Tensor 沿原策略释放。新策略实现 `MemoryStrategy`，需要跨流时实现 `StreamOrderedStrategy` 的 `record_stream`。普通自定义策略会拒绝外流交接。

```cpp
rt::MemoryManager memory(device);
auto client = memory.bind(stream);
ops::Context ctx(device);
ctx.stream = stream;
ctx.acquire_workspace = [client](std::size_t bytes) mutable {
  auto storage = client.allocate(bytes);
  return ops::WorkspaceLease{
      std::shared_ptr<void>(storage.retain(), storage.mutable_data()), bytes};
};
```

每条流构造一次。CPU 使用空流，加速器使用显式创建的流。闭包按值持有 client，工作区地址通过别名 shared_ptr 和原存储共用寿命。算子只能在该流使用这个临时区，跨流时必须先建立依赖。若有额外对齐要求，可用 `ExecutionContext::workspace(bytes, alignment)` 并检查实际地址。图捕获前申请固定工作区，传入 `ctx.workspace` 和 `ctx.workspace_size_in_bytes`，将对应 Storage 放在图的 Resources。不同并发回放不能无序共用可写临时区。

## 4. 跨流和执行生命周期

提供 `<infini/ops/rt.h>` 的新版 Ops 可用 `ops::make_context(client)` 构造上下文，在提交时使用 `ops::read(ctx, x)` 和 `ops::write(ctx, y)`。默认创建的 Tensor 和内置 client 创建的 Tensor 都支持这种用法。单流池创建的 Tensor 也支持在池自己的流上读写，不能直接交给其他流。实际发生的 RT 阻塞复制自动登记已知的设备读写，用户负责预先排好外部地址和未登记操作的依赖。`Resources::hold` 只做校验与保活，不安排依赖。读写入口不接管张量的所有权。先用 `rt::inspect_view` 验证外部实际数据描述符，规划时的空地址占位符除外。不要把复制出来的只读描述符当作写授权。

在启用 `runtime/contiguous_cat` 的设备 SDK 上，按下方消费工程配置再加 `-DRT_OPS_DEVICE=ON`，可验证两条流、转置子视图、混合创建方式和工作区。

同流只需按顺序提交，循环内可复用指针。跨流时在**提交该阶段的工作前**取一次指针。

```cpp
auto writer = memory.bind(a);
auto x = writer.empty({{32, 64}, rt::DataType::kFloat32, {}});
auto* p = x.mutable_data();       // 在 a 提交写入
const auto* q = x.data(b);        // 在 b 提交读取
const auto* r = x.data(c);        // 在 c 提交读取
auto* next = x.mutable_data(a);   // 两路读取均已提交，再在 a 提交下次写入
```

以上注释处表示实际提交点。分配所属策略为整个分配及其所有别名安排依赖。指针、描述符和 shared_ptr 都不会自动检测后续使用。多线程调用方必须协调“登记到提交”这一段，不能在读者尚未提交时启动下一写阶段。全程采用协作式单写多读，RT 不登记框架身份。裸指针和复制出的可变描述符是受信边界。

- Storage 的等价入口是 `record_stream(stream, access)`。与 [PyTorch record_stream](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.record_stream.html) 对照时要区分分配寿命和读写顺序。这里的内置策略同时处理已登记的读写依赖。底层顺序要求可参考 [CUDA 流有序分配](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)。
- 为每条流构建一次 `auto exec = rt::ExecutionContext::on(device, stream, &client)`，队列与图复制同一上下文。其流和分配器均为借用。切换原生上下文或重建流时重新绑定。可用 `consumer.wait(done)` 等待另一条队列的 `submit_async` 完成点。消费者也要保活自己使用的对象。
- 通过 `Resources::hold(tensor, access)` 保留输入输出，`hold(storage)` 保留工作区。捕获前完成计划选择、预热和分配。捕获期间只记录可捕获的工作，不做队列轮询、跨流内存交接、阻塞拷贝或临时扩池。回放保留原地址，换绑框架对象不会更新已捕获的指针。
- 停止提交后完成图释放，排空队列，释放所有别名和工作区，再对各借用流调用 `memory.retire_stream(stream)`，最后销毁原生流。不要在每个算子结束时 trim。将主动回收放在阶段边界。
- 提交异常时工作可能已部分执行。保留队列和流，修复环境后重试 drain，避免重复提交同一回调。读取 `queue.stats()` 和 `rt::execution_diagnostics()`。无法确认完成的对象会隔离，已知字节数不涵盖外部 owner 和厂商内部资源。持续新增隔离时停止接收新工作，保存原生错误、设备和代次，按服务策略重建工作进程。

## 5. 验收和迁移顺序

从 InfiniRT 仓库根目录执行以下命令。示例将 CPU 版 InfiniRT 和启用内置 CPU Add 的 InfiniOps 安装到同一个**全新前缀**，再通过安装包构建调用方。

切换 Ops 版本时，请为每组版本使用独立构建目录和全新安装前缀，或分别使用只含 RT、只含 Ops 的两个前缀。若 RT 的安装目录还留有另一版 Ops 的头文件，即使 CMake 选中了正确的 Ops 库，编译器也可能先找到旧头文件。遇到注册表异常时，同时检查编译器的 include 顺序和运行时的动态库路径。

```sh
prefix="$PWD/build/ops-prefix"
cmake -S . -B build/rt-cpu -DWITH_CPU=ON -DINFINI_RT_BUILD_LEGACY=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build build/rt-cpu --target install -j4
cmake -S ../InfiniOps -B build/ops-cpu -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/ops-cpu --target install -j4
cmake -S tests/compat/infiniops -B build/ops-bridge -DCMAKE_PREFIX_PATH="$prefix"
cmake --build build/ops-bridge -j4
ctest --test-dir build/ops-bridge -V
```

1. [安装包联调](../tests/compat/infiniops/bridge.cc) 以非零偏移、转置和只读视图调用真实 CPU Add。检查六个结果、共享存储身份、工作区归还和最终活跃分配数。成功输出 `OPS_BRIDGE_OK add=6 offset=12 strides=1,3 workspace=4096 live=0`。
2. 接入框架入口的 empty、视图和工作区，保持已生成的算子签名。增加空轴、标量、广播、别名、非对齐子视图和拒绝负步长的用例。禁止通过复制 descriptor 给只读 Tensor 提权。
3. 为目标设备的实际 provider 增加三流交接、图回放、释放和异常路径测试。对比直接 stride 读取、显式物化后复用和融合实现。分别记录分配次数、传输次数、提交耗时和设备完成耗时。
4. 对外发布前用同一批运行库重新编译适配器。旧二进制中的内联模板不会自动获得新的借用检查。更多约束见 [托管接口](api/managed.md) 和 [兼容性说明](compatibility.md)。

## 6. 后续产品接入计划

本阶段只更新 RT。通用 Cat 或 Add 验证通过，只证明被测 SDK 和调用路径可用。正式产品仍需以配套的 RT、Ops、框架和厂商 SDK 做独立验收。

### 第一步　建立可回退的候选组合

1. 从干净提交安装 RT，在不同前缀保留现网版本和候选版本。分别记录源码提交、安装后的动态库 SHA-256、后端、厂商 SDK 版本、架构、编译器及标准库 ABI。核对 CMake 的 `InfiniRT_MANAGED_API_LEVEL` 至少为 2。不要把本地 dirty 版本或未提交归档当成发布提交。
2. 在 Ops 仓库为 LM、InfiniTensor 和训练配置各增加一个候选组合。核对产品配置和 `RuntimeProvenance.cmake` 的约束，使用真实的 `INFINIOPS_PINNED_RT_REVISION` 和 `INFINIOPS_PINNED_RT_SHA256`。禁止只替换动态库、伪造修订号或关闭校验。固定版本的原有组合继续可用。
3. 每个组合从新的构建目录安装，再由独立工程消费。检查实际加载的库路径，确认只有一个 RT 实例。先在 CPU 和 A100 验证，再按产品已经支持的后端扩展。所有新分配入口都使用同一原生上下文内的共享 Arena 或显式隔离策略。

### 第二步　分别验证上层语义

| 组件 | 下一阶段接入点 | 验收要求 |
|---|---|---|
| InfiniOps | 每条流绑定 client，普通算子使用 make_context、read、write；捕获前完成交接、计划选择与固定工作区分配 | 常规和单流池 Cat、Add、输出重用、只读输入、零工作区、捕获失败后重试；核对传输和额外分配次数 |
| InfiniLM | 从真实执行器的权重、KV Cache、请求临时区开始；保留历史内存回调直到迁移通过 | 固定输入比对 prefill、逐 token 解码、请求取消与重建、图回放，检查结束后活跃字节回落 |
| InfiniTensor | 根 Blob 保留 Storage，子 Blob 只应用一次偏移；按实际 stride 交给算子；图规划和复用需要明确完成点 | 走真实图执行器，覆盖重叠子视图、分支读者、重绑定、图生命周期和内存规划复用 |
| InfiniTrain | 分配回调捕获 client，并在上层安排梯度和通信流的依赖 | 固定随机种子的前向、反向、梯度累积、一次优化器更新和回收。与原实现比较损失、梯度、参数及峰值显存 |
| PyTorch | 在独立适配器里处理 dtype、stride、偏移、owner 和非默认流，按需提供 DLPack | 原对象先释放仍可读，最后一个别名只释放一次；双向非默认流可见性不依赖设备级同步。禁止导出期间换址，自动微分与版本计数由上层负责 |

跨框架共享的前提是双方使用相同的 RT 管理存储并遵守读写顺序。普通外部指针导入不能恢复原有依赖或根容量。不得由原始地址反推写权限。只读别名、可写别名和映射范围应在框架边界检查。

### 第三步　发布和回退

候选组合需同时通过旧版兼容测试、关闭 legacy 的独立构建、框架短任务和持续负载。记录功能差异、分配次数、显存水位、吞吐和尾延迟，使用同机同数据的配对基准。先灰度替换完整组合，失败时整体回退 RT、Ops、框架插件与部署清单。只有当所有在用配置都有纯现代入口后，才移除历史调用。

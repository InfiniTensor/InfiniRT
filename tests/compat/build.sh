#!/usr/bin/env bash
# Linux x86_64, CUDA 12.8, SM89, GCC 13. Run from an isolated directory.
set -euo pipefail
root=$PWD
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export NCCL_HOME=${NCCL_HOME:-/usr/local/nccl_cuda_12.8}
export PATH=$HOME/.local/bin:$CUDA_HOME/bin:$PATH
export INFINILM_CXX11_ABI=1
mods=LM/third_party/InfiniCore/submodules
for source in ref Core LM IT "$mods"/{InfiniOps,InfiniCCL,InfiniRT} IT/3rd-party/{InfiniOps,InfiniRT}; do
  test -d "$source"
done
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release)
cuda=(-DWITH_NVIDIA=ON -DCMAKE_CUDA_ARCHITECTURES=89)
install_project() {
  local src=$1 prefix=$2
  shift 2
  cmake -S "$src" -B "$prefix-bld" "${common[@]}" "${cuda[@]}" \
    -DCMAKE_INSTALL_PREFIX="$root/$prefix" "$@"
  cmake --build "$prefix-bld" -j6
  cmake --install "$prefix-bld"
}
install_project "$mods/InfiniRT" rt-lm -DWITH_CPU=ON -DINFINI_RT_BUILD_TESTING=OFF
install_project IT/3rd-party/InfiniRT rt-it -DWITH_CPU=ON -DINFINI_RT_BUILD_TESTING=OFF
install_project ref final -DWITH_CPU=ON -DINFINI_RT_BUILD_TESTING=ON
ctest --test-dir final-bld --output-on-failure
mkdir -p rt-c/lib
g++ -std=c++17 -O3 -fPIC -shared -ICore/include -I"$CUDA_HOME/include" \
  -DENABLE_NVIDIA_API -DENABLE_CPU_API Core/src/infinirt/infinirt.cc \
  Core/src/infinirt/cpu/infinirt_cpu.cc -x c++ Core/src/infinirt/cuda/infinirt_cuda.cu \
  -L"$CUDA_HOME/lib64" -lcudart -ldl -o rt-c/lib/libinfinirt.so
g++ -std=c++17 -O3 -ICore/include ref/tests/compat/legacy_bench.cc \
  -Lrt-c/lib -linfinirt -Wl,-rpath-link,"$CUDA_HOME/lib64" -o c-A-bench
bash ref/tests/compat/audit_legacy.sh
install_project "$mods/InfiniOps" ops-lm -DWITH_CPU=ON -DINFINI_RT_ROOT="$root/rt-lm" \
  -DWITH_TORCH=OFF -DBUILD_NVIDIA_FLASH_INFERENCE=OFF -DBUILD_NVIDIA_W4_MARLIN=OFF
install_project IT/3rd-party/InfiniOps ops-it -DWITH_CPU=ON -DINFINI_RT_ROOT="$root/rt-it" -DWITH_TORCH=OFF
install_project "$mods/InfiniCCL" ccl -DINFINI_RT_ROOT="$root/rt-lm"
for mode in orig rebuilt; do
  lmrt=rt-lm; itrt=rt-it; it=A
  if [[ $mode == rebuilt ]]; then lmrt=final; itrt=final; it=rebuilt; fi
  cmake -S IT -B it-$it "${common[@]}" -DBUILD_TEST=ON -DUSE_BACKTRACE=OFF \
    -DUSE_INFINIOPS_KERNELS=ON -DUSE_INFINIOPS_ATEN_KERNELS=OFF \
    -DINFINIRT_ROOT="$root/$itrt" -DINFINIOPS_ROOT="$root/ops-it"
  cmake --build it-$it -j8 --target test_graph_capture test_copy_graph_capture \
    test_workspace_graph_capture test_lazy_allocator test_graph test_graph_replace
  (
    out=$root/lm-$mode
    mkdir -p "$out"
    cp -a ops-lm/. ccl/. "$lmrt"/. "$out/"
    export PYBIND11_INCLUDE="$root/IT/3rd-party/pybind11/include" INFINI_ROOT="$out"
    export LD_LIBRARY_PATH=$out/lib:$CUDA_HOME/lib64:$NCCL_HOME/lib
    cd LM
    xmake f -y -c -m release -o "$out/build"
    xmake build -j5 test_tensor_empty_view
    xmake build -j5 test_operator_tuning
  )
done
bash ref/tests/compat/run_frameworks.sh

#!/usr/bin/env bash
# Run from the directory containing the two unchanged framework checkouts.
set -euo pipefail
root=$PWD
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export NCCL_HOME=${NCCL_HOME:-/usr/local/nccl_cuda_12.8}
export INFINITENSOR_REQUIRE_GRAPH_CAPTURE=1
export PATH=$HOME/.local/bin:$CUDA_HOME/bin:$PATH
for group in A B C; do
  it=A; lm=orig; itrt=final; lmrt=final
  if [[ $group == A ]]; then itrt=rt-it; lmrt=rt-lm; fi
  if [[ $group == C ]]; then it=rebuilt; lm=rebuilt; fi
  export LD_LIBRARY_PATH=$root/$itrt/lib:$root/ops-it/lib:$CUDA_HOME/lib64
  ldd it-$it/test_graph_capture | grep infini
  ctest --test-dir it-$it -V -R '^(test_graph_capture|test_copy_graph_capture|test_workspace_graph_capture|test_lazy_allocator|test_graph|test_graph_replace)$'
  dir=$root/lm-$lm/build/linux/x86_64/release
  export LD_LIBRARY_PATH=$root/$lmrt/lib:$root/lm-$lm/lib:$dir:$CUDA_HOME/lib64:$NCCL_HOME/lib
  ldd $dir/test_tensor_empty_view | grep infini
  $dir/test_tensor_empty_view
  $dir/test_operator_tuning
  if [[ $group != B ]]; then
    src=ref/tests/compat/framework_bench.cc
    common=(-O3 -std=c++17 -DWITH_CPU=1 -DWITH_NVIDIA=1 -I$CUDA_HOME/include -L$CUDA_HOME/lib64)
    g++ "${common[@]}" -DBENCH_LM -I$root/LM/csrc -I$root/LM/third_party/spdlog/include -I$root/LM/third_party/json/single_include -I$lmrt/include -Ilm-$lm/include -Ilm-$lm/include/infiniccl "$src" -L$dir -L$lmrt/lib -Llm-$lm/lib -linfinilm_runtime -linfiniops -linfinirt -linfiniccl -lcudart -pthread -o lm-$group-bench
    g++ "${common[@]}" -DBUILD_TEST=1 -DINFINITENSOR_INFINIRT_HAS_GRAPH_API=1 -IIT/include -IIT/3rd-party/googletest/googletest/include -IIT/3rd-party/pybind11/include -I"$(python3.11 -c 'import sysconfig;print(sysconfig.get_path("include"))')" -IIT/3rd-party/nlohmann_json_cmake_fetchcontent/single_include -I$itrt/include "$src" -Lit-$it -L$itrt/lib -Lops-it/lib -lInfiniTensor -linfiniops -linfinirt -lcudart -fopenmp -o it-$group-bench
    if [[ $group == C ]]; then
      src=ref/tests/compat/bridge.cc
      g++ "${common[@]}" -DBENCH_LM -I$root/LM/csrc -I$root/LM/third_party/spdlog/include -I$root/LM/third_party/json/single_include -I$lmrt/include -Ilm-$lm/include -Ilm-$lm/include/infiniccl "$src" -L$dir -L$lmrt/lib -Llm-$lm/lib -linfinilm_runtime -linfiniops -linfinirt -linfiniccl -lcudart -pthread -o lm-$group-bridge
      ./lm-C-bridge
      export LD_LIBRARY_PATH=$root/final/lib:$root/ops-it/lib:$root/it-rebuilt:$CUDA_HOME/lib64
      g++ "${common[@]}" -DBUILD_TEST=1 -DINFINITENSOR_INFINIRT_HAS_GRAPH_API=1 -IIT/include -IIT/3rd-party/googletest/googletest/include -IIT/3rd-party/pybind11/include -I"$(python3.11 -c 'import sysconfig;print(sysconfig.get_path("include"))')" -IIT/3rd-party/nlohmann_json_cmake_fetchcontent/single_include -I$itrt/include "$src" -Lit-$it -L$itrt/lib -Lops-it/lib -lInfiniTensor -linfiniops -linfinirt -lcudart -fopenmp -o it-$group-bridge
      ./it-C-bridge
    fi
  fi
done

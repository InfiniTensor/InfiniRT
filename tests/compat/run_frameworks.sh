#!/usr/bin/env bash
# Run from the directory containing the two unchanged framework checkouts.
set -euo pipefail
root=$PWD
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export NCCL_HOME=${NCCL_HOME:-/usr/local/nccl_cuda_12.8}
export INFINITENSOR_REQUIRE_GRAPH_CAPTURE=1
export PATH=$HOME/.local/bin:$CUDA_HOME/bin:$PATH
# Check each executable, since a transitive dependency can have its own RPATH.
check_rt() {
  local executable=$1 expected=$2 deps actual
  deps=$(ldd "$executable")
  if grep -q 'not found' <<<"$deps"; then
    printf '%s\n' "$deps" >&2
    exit 1
  fi
  actual=$(awk '$1 == "libinfinirt.so" && $2 == "=>" {print $3}' <<<"$deps")
  if [[ -z "$actual" || "$(realpath -e "$actual")" != "$(realpath -e "$expected/lib/libinfinirt.so")" ]]; then
    echo "$executable loaded unexpected InfiniRT: $actual" >&2
    exit 1
  fi
  echo "$executable uses $actual"
}
it_tests=(test_graph_capture test_copy_graph_capture test_workspace_graph_capture
          test_lazy_allocator test_graph test_graph_replace)
pattern=$(IFS='|'; echo "^(${it_tests[*]})$")
for group in A B C; do
  it=A; lm=orig; itrt=final; lmrt=final
  if [[ $group == A ]]; then itrt=rt-it; lmrt=rt-lm; fi
  if [[ $group == C ]]; then it=rebuilt; lm=rebuilt; fi
  export LD_LIBRARY_PATH=$root/$itrt/lib:$root/ops-it/lib:$CUDA_HOME/lib64
  for test_name in "${it_tests[@]}"; do
    check_rt "it-$it/$test_name" "$root/$itrt"
  done
  ctest --test-dir "it-$it" --no-tests=error -V -R "$pattern"
  dir=$root/lm-$lm/build/linux/x86_64/release
  export LD_LIBRARY_PATH=$root/$lmrt/lib:$root/lm-$lm/lib:$dir:$CUDA_HOME/lib64:$NCCL_HOME/lib
  check_rt "$dir/test_tensor_empty_view" "$root/$lmrt"
  check_rt "$dir/test_operator_tuning" "$root/$lmrt"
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
      check_rt ./lm-C-bridge "$root/final"
      ./lm-C-bridge
      export LD_LIBRARY_PATH=$root/final/lib:$root/ops-it/lib:$root/it-rebuilt:$CUDA_HOME/lib64
      g++ "${common[@]}" -DBUILD_TEST=1 -DINFINITENSOR_INFINIRT_HAS_GRAPH_API=1 -IIT/include -IIT/3rd-party/googletest/googletest/include -IIT/3rd-party/pybind11/include -I"$(python3.11 -c 'import sysconfig;print(sysconfig.get_path("include"))')" -IIT/3rd-party/nlohmann_json_cmake_fetchcontent/single_include -I$itrt/include "$src" -Lit-$it -L$itrt/lib -Lops-it/lib -lInfiniTensor -linfiniops -linfinirt -lcudart -fopenmp -o it-$group-bridge
      check_rt ./it-C-bridge "$root/final"
      ./it-C-bridge
    fi
  fi
done

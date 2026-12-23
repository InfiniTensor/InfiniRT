#!/usr/bin/env bash
# Run from the directory containing the two unchanged framework checkouts.
set -euo pipefail
root=$PWD
source "$(dirname "$0")/environment.sh"
export INFINITENSOR_REQUIRE_GRAPH_CAPTURE=1
pyinclude=$("$PYTHON" -c 'import sysconfig;print(sysconfig.get_path("include"))')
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
common=(-O3 -std=c++17 -DWITH_CPU=1 -DWITH_NVIDIA=1 -I"$CUDA_HOME/include" -L"$CUDA_HOME/lib64")
build_drivers() {
  local src=$1 kind=$2
  "$CXX" "${common[@]}" -DBENCH_LM -ILM/csrc -ILM/third_party/spdlog/include \
    -ILM/third_party/json/single_include -I"$lmrt/include" -I"lm-$lm/include" \
    -I"lm-$lm/include/infiniccl" "$src" -L"$dir" -L"$lmrt/lib" -L"lm-$lm/lib" \
    -linfinilm_runtime -linfiniops -linfinirt -linfiniccl -lcudart -pthread -o "lm-$group-$kind"
  "$CXX" "${common[@]}" -DBUILD_TEST=1 -DINFINITENSOR_INFINIRT_HAS_GRAPH_API=1 \
    -IIT/include -IIT/3rd-party/googletest/googletest/include -IIT/3rd-party/pybind11/include \
    -I"$pyinclude" -IIT/3rd-party/nlohmann_json_cmake_fetchcontent/single_include \
    -I"$itrt/include" "$src" -L"it-$it" -L"$itrt/lib" -Lops-it/lib \
    -lInfiniTensor -linfiniops -linfinirt -lcudart -fopenmp -o "it-$group-$kind"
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
  mapfile -t dirs < <(find -L "$root/lm-$lm/build" -type f -name test_tensor_empty_view -printf '%h\n')
  if (( ${#dirs[@]} != 1 )); then
    echo "Expected one InfiniLM test build under lm-$lm/build" >&2
    exit 1
  fi
  dir=${dirs[0]}
  export LD_LIBRARY_PATH=$root/$lmrt/lib:$root/lm-$lm/lib:$dir:$CUDA_HOME/lib64:$NCCL_HOME/lib
  check_rt "$dir/test_tensor_empty_view" "$root/$lmrt"
  check_rt "$dir/test_operator_tuning" "$root/$lmrt"
  "$dir/test_tensor_empty_view"
  "$dir/test_operator_tuning"
  if [[ $group != B ]]; then
    build_drivers ref/tests/compat/framework_bench.cc bench
    printf '%s\n' "$dir" "$root/lm-$lm/lib" > "lm-$group-bench.paths"
    printf '%s\n' "$root/it-$it" "$root/ops-it/lib" > "it-$group-bench.paths"
    if [[ $group == C ]]; then
      build_drivers ref/tests/compat/bridge.cc bridge
      check_rt ./lm-C-bridge "$root/final"
      ./lm-C-bridge
      export LD_LIBRARY_PATH=$root/final/lib:$root/ops-it/lib:$root/it-rebuilt:$CUDA_HOME/lib64
      check_rt ./it-C-bridge "$root/final"
      ./it-C-bridge
    fi
  fi
done

#!/usr/bin/env bash
# Run with absolute paths to a clean InfiniTrain checkout (including its
# pinned Eigen/glog), InfiniLM, and one installed InfiniRT prefix. Set
# BASELINE=ON for the pre-MemoryManager SDK. Use a fresh build each time.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${TRAIN_ROOT:?}" "${LM_ROOT:?}" "${RT_PREFIX:?}"
work=$(mktemp -d "${TMPDIR:-/tmp}/infinirt-memory.XXXXXXXX")
echo "Work directory $work"
cd "$work"
cmake -S "$TRAIN_ROOT/third_party/glog" -B glog -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$work/prefix" -DWITH_GFLAGS=OFF -DWITH_GTEST=OFF \
  -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build glog -j4
cmake --install glog
mkdir objects
cxx=${CXX:-g++}
flags=(-std=c++20 -O1 -fPIC -ffunction-sections -fdata-sections
       -DGLOG_USE_GLOG_EXPORT -I"$TRAIN_ROOT" -Iprefix/include
       -I"$TRAIN_ROOT/third_party/eigen")
if ! echo '#include <format>' | "$cxx" -std=c++20 -x c++ -E - >/dev/null 2>&1; then
  : "${FMT_ROOT:?Use fmt 10.2.1 for compilers without std::format}"
  flags+=(-I"$FMT_ROOT/include")
  "$cxx" "${flags[@]}" -c "$FMT_ROOT/src/format.cc" -o objects/fmt.o
fi
for unit in device core/runtime/device_guard datatype nn/parallel/rank \
            nn/parallel/global core/privateuse1_backend tensor; do
  src="$TRAIN_ROOT/infini_train/src/$unit.cc"
  if [[ -f objects/fmt.o ]] && grep -q '#include <format>' "$src"; then
    sed -e 's@#include <format>@#include <fmt/format.h>@' \
        -e 's@std::format(@fmt::format(@g' "$src" > "$work/${unit##*/}.cc"
    src="$work/${unit##*/}.cc"
  fi
  "$cxx" "${flags[@]}" -c "$src" -o "objects/${unit##*/}.cc.o"
done
cmake -S "$here" -B bridge -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT_PREFIX" -DBASELINE="${BASELINE:-OFF}" \
  -DTRAIN_OBJECT_DIR="$work/objects" -DGLOG_PREFIX="$work/prefix" \
  -DLM_ROOT="$LM_ROOT" -DTRAIN_ROOT="$TRAIN_ROOT" \
  -DEIGEN_ROOT="$TRAIN_ROOT/third_party/eigen"
cmake --build bridge -j3
ldd bridge/memory_bridge | grep libinfinirt
bridge/memory_bridge

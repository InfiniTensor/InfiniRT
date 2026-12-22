#!/usr/bin/env bash
# Compare Linux SDKs built with the same compiler, ABI and backend flags.
set -euo pipefail
export LC_ALL=C
out=${3:-evidence/exports}
mkdir -p "$out"
exports() {
  # Compare public out-of-line definitions, excluding compiler-emitted
  # inline functions, template instantiations and other weak symbols.
  nm -D --defined-only -P "$1/lib/libinfinirt.so" |
    awk '$1 ~ /^_ZN[KVRrO]*6infini2rt/ && $2 ~ /^[TDBR]$/ {print $1}' | sort -u
}
exports "${1:?baseline prefix required}" > "$out/baseline"
exports "${2:?candidate prefix required}" > "$out/candidate"
if [[ ! -s "$out/baseline" ]]; then
  echo "No InfiniRT symbols found in baseline." >&2
  exit 1
fi
comm -23 "$out/baseline" "$out/candidate" > "$out/missing"
if [[ -s "$out/missing" ]]; then
  echo "Missing InfiniRT exports" >&2
  c++filt < "$out/missing" >&2
  exit 1
fi
echo "Preserved $(wc -l < "$out/baseline") strong InfiniRT exports."

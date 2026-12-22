#!/usr/bin/env bash
# Linux, from a directory containing the release prefixes, Core and ref.
set -euo pipefail
out=${1:-evidence/abi}
mkdir -p "$out"
for h in infinirt.h infinicore.h; do
  cmp Core/include/$h final/include/$h
done
for group in rt-c final; do
  headers=$group/include
  if [[ $group == rt-c ]]; then headers=Core/include; fi
  gcc -E -P -x c -I"$headers" "$headers/infinirt.h" > "$out/$group.i"
  python3 - "$out/$group.i" > "$out/$group.prototypes" <<'PY'
import pathlib, re, sys
source = pathlib.Path(sys.argv[1]).read_text()
decls = [" ".join(s.split()) + ";" for s in source.split(";")
         if re.search(r"\binfiniStatus_t\s+infinirt\w+\s*\(", s)]
if len(decls) != 35:
    raise SystemExit(f"unexpected historical declaration count {len(decls)}")
print(*sorted(decls), sep="\n")
PY
  lib=$PWD/$group/lib
  nm -D --defined-only "$lib/libinfinirt.so" | awk '$3 ~ /^infinirt/ {print $3}' | sort > "$out/$group.exports"
  grep -oE 'infinirt[[:alnum:]_]+\(' "$out/$group.prototypes" | tr -d '(' | sort > "$out/$group.names"
  diff -u "$out/$group.names" "$out/$group.exports"
  export LD_LIBRARY_PATH=$lib:$CUDA_HOME/lib64
  gcc -std=c11 -I"$headers" ref/tests/test_legacy.c -L"$lib" -linfinirt -o "$out/$group-test"
  for binary in rt-c "$group"; do
    ldd "$out/$binary-test" | grep -F "libinfinirt.so => $lib/libinfinirt.so"
    "$out/$binary-test" > "$out/$group-$binary.txt"
    diff -u "$out/rt-c-rt-c.txt" "$out/$group-$binary.txt"
  done
done
diff -u "$out/rt-c.prototypes" "$out/final.prototypes"
diff -u "$out/rt-c.exports" "$out/final.exports"
echo "Legacy ABI and behavior PASS"

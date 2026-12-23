# Runtime microbenchmarks

Enable `INFINI_RT_BUILD_PERFORMANCE_TESTING` and build the desired targets.
Run CTest with `-L performance` or start the executables
from the build tree. For the separate framework harness see
[consumer checks](../compat/README.md).

## Stream-ordered allocation

`perf_stream_pool 0` validates changing inputs. A positive argument is the
iteration count for warmed same-stream and idle cross-stream allocation
and release. The timing build disables symbol interposition. On Linux build
`stream_pool_counters` explicitly to count event operations separately.

## Cross-queue storage reuse

`perf_storage_reuse [sizes] [devices] [samples]` runs one worker per selected device
(default two) with 64 sizes by default. Select idle devices with the SDK
visibility mask. Each worker retires blocks on two queues, allocates distinct
sizes that miss, then verifies exact address reuse for each original size.
Workers synchronize before and after each timed interval. After one warmup
round, the program reports the mean over five rounds by default.
The timings cover public allocation calls, including native allocation on a
miss. Setup, checking, and drain are outside the timed intervals. Compare one
and two devices at several sizes to assess contention. CTest skips this test
when fewer than two devices or no native context identity are available.

## Hygon graph replay after a wait

Linux Hygon builds expose `perf_hygon_replay` and `perf_hygon_completion`.
The latter requires two devices. The manual procedure below also works
when comparing an earlier installed SDK.

Build once with the master SDK and run the identical executable against both
libraries. Keep the DTK library paths in the environment. Use an idle device.

~~~bash
set -e
g++ -std=c++17 -O3 -DWITH_HYGON=1 tests/performance/hygon_replay.cc -o replay \
    -I"$BASE/include" -I"$CUDA_HOME/include" \
    -L"$BASE/lib" -L"$CUDA_HOME/lib64" -linfinirt -lcudart -lcuda -pthread
order=("$BASE" "$NEXT")
for i in audit 0 1 2 0 1 2; do
    for sdk in "${order[@]}"; do
        echo "$i $sdk"
        LD_LIBRARY_PATH="$sdk/lib:$LD_LIBRARY_PATH" ./replay "$i"
    done
    order=("${order[1]}" "${order[0]}")
done
~~~

The audit checks every byte after 64 input changes. Timing rotates three
fresh-stream cases with no waits (0), a single wait before warmup (1), and
a wait before every launch (2). Compare paired total_us values for each
shape, wait pattern and stream type. The replay stream is either created by
InfiniRT (nonblocking=0) or supplied by the SDK with cudaStreamNonBlocking
(nonblocking=1). Each measurement includes the final synchronization
after 5,000 launches. submit_us excludes that synchronization. Use the Hygon
CTest for concurrent correctness and polling coverage.

For repeatable Linux measurements, check the CPU and device NUMA topology
with `lscpu -e=CPU,NODE,CORE` and `rocm-smi --showtoponuma`. DTK helper
threads can expand their CPU masks even when the process starts under
`taskset`. Pick idle, distinct physical cores near the card. Set `MAIN` to
one core and `AUX` to a comma-separated list of one core per helper, in
increasing thread-ID order. Replace the launch line above with

~~~bash
REPLAY_AUX_CPUS="$AUX" LD_LIBRARY_PATH="$sdk/lib:$LD_LIBRARY_PATH" \
    taskset -c "$MAIN" ./replay "$i"
~~~

With this option the benchmark binds its own helpers before warmup and
checks thread identities and affinity before and after timing. A count
mismatch reports the observed number of helpers. A failed check exits
with status 5. Leave `REPLAY_AUX_CPUS` unset for the default behavior.
Run audit separately under the same placement. For a noisy comparison
alternate BASE/NEXT/NEXT/BASE and NEXT/BASE/BASE/NEXT blocks, using the
same offset within each block. Compare the two BASE runs and the two
NEXT runs in each block to measure same-library variation.

## Hygon synchronization and readback

Build `hygon_completion.cc` with the same command as `hygon_replay.cc` above,
changing the output name to `completion`. Select two idle devices. Run each
case in a fresh process with either SDK on the library path. Alternate which
library goes first over at least eight pairs.

~~~bash
for phase in eager drained peer; do
    LD_LIBRARY_PATH="$sdk/lib:$LD_LIBRARY_PATH" ./completion "$phase"
done
~~~

`eager` never submits a graph. `drained` completes a graph on each device
before timing. `peer` measures the first card while the second still has a
graph batch awaiting its explicit completion call. The program prints the
phase, operation, sample number and microseconds per call, taking the slower
worker for concurrent measurements. Compare the mean of the five samples
per process for each operation separately. Each sample includes 10,000
empty synchronizations or 600 synchronous reads. Input changes and output
checks are outside the timed region.

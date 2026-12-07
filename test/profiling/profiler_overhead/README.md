# Profiler overhead benchmark (XPU vs CUDA)

Measures how much host latency `torch.profiler` adds to a single op when device
activity (`ProfilerActivity.XPU` / `CUDA`) is recorded, compared with CPU-only
profiling. Kernel sizes are calibrated once on XPU and reused unchanged on CUDA
so both backends run the same shapes.

Only torch and the standard library are needed. `matplotlib` is optional
(charts in the report).

## Method

- Ops: `add` (fp32), `gemm` (`torch.mm`, bf16), `h2d` (`copy_` from pinned
  host memory, `non_blocking=True`), `fill` (`fill_`).
- Sizes: small / medium / large = 1-5 / 10-30 / 100-200 us of kernel time on
  the calibration device.
- Scenarios: each size isolated, plus orderings (`sm, ms, sml, slm, lms, lsm,
  msl, mls`) where one profiler step runs the op at each size in order.
- Schedule: `skip_first=100, wait=50, warmup=50, active=10200, repeat=1`
  (`--quick`: `active=1000`). Each scenario is its own profiler session.
- Every step syncs the device after its calls, outside the op ranges. Without
  it the launch queue fills up for long kernels and the launch blocks inside the
  op range, hiding the profiler cost; on XPU the kernel-to-op correlation is
  also lost for part of the calls when the device runs far behind the host.
- One process per (op, mode), `--repeats` times (default 5); the mode order is
  reversed on every other repeat so slow drift does not favor one mode. Pinned
  with `taskset` (`--cpus`, default `0-7`).
- Host latency per call = mean `cpu_time_total` of the op's events, per input
  size (for isolated scenarios the same as `cpu_time_total / count` from
  `key_averages()`); overhead = device-mode latency - cpu_only latency. Also
  recorded: wall clock per step, and the time of the step that stops and
  flushes the trace. Self CPU time is not compared: in device mode the launch
  API events become children of the op, so its self time drops by the launch
  cost and is no longer comparable with cpu_only.

### Kernel bubbles

**Why.** In latency-critical models (LLM decode, small batches) most kernels run
for only a few microseconds, so the idle time between kernels (the "bubble")
decides the step time. Profiling real workloads on XPU showed gaps of about 6 us
between tiny kernels where about 0.5 us is expected. This scenario measures how
much of that gap the device profiler (PTI on XPU, CUPTI on CUDA) causes, with the
same code on both backends.

**What runs.** Every profiler step launches a burst of `--bubble` tiny kernels
back-to-back (default `100,1000`) with no sync in between, then syncs once. The
burst cycles through `--bubble-ops` (default `add,gemm,fill`), each at its
smallest size, so consecutive kernels differ as they do in a model. Every
`(variant, burst)` runs in three modes, one process each:

- `off`: no profiler. This is the baseline gap of the runtime and the device.
- `cpu_only`: `torch.profiler` with `ProfilerActivity.CPU`.
- `device`: `torch.profiler` with CPU + XPU / CUDA activity (PTI / CUPTI on).

**Two variants**, because a gap between two kernels has two possible causes:

- `launch`: the burst starts on an idle device. A tiny kernel finishes before
  the host has launched the next one, so the device waits for the host and the
  gap equals the host launch cost. Any profiler cost added to every launch
  (e.g. correlation IDs, API callbacks) shows up directly as a wider gap. This is
  the situation of a model whose host side cannot keep ahead of the device.
- `queued`: each step first runs a long "head" GEMM that takes
  `--head-us-per-kernel` (60 us) x burst on the device. runner.py sizes it once
  per burst, so all three modes run the same head (bench.py run by hand sizes it
  itself, or takes `--head-m` / `--heads`). It is one GEMM sized for that time (from its time at M=N=K=4096, within a quarter of free device
  memory) and repeated only as often as needed (usually once or twice), so the
  launch queue holds little more than the burst. While the device is busy with it, the host
  enqueues the whole burst, and the tiny kernels then run straight from the
  queue. Host launch cost no longer matters, so the
  remaining gap is made on the device side: runtime/driver scheduling plus
  whatever the profiler adds per kernel on the device (e.g. timestamp
  collection). The benchmark flags every step where the host had not finished
  launching the burst by the time the device got through the head and the
  burst's first kernel. The `queued` metrics use only the steps where the host
  got ahead; the report shows the share when it is below 100%, and the head must
  then be made longer (raise `--head-us-per-kernel`).

**How the gap is measured.** A device event (`torch.xpu.Event` /
`torch.cuda.Event`) is recorded right after the burst's first launch and
another right after its last, so the device span runs from the end of the first
kernel to the end of the last. In `queued` it holds the other kernels plus the
n-1 gaps between the burst's kernels. In `launch` the device is idle when an
event is submitted, so each event completes when the host submits it, not when
the neighboring kernel ends; the span edges then move by up to one launch,
which is small against n launches and cancels in the slot differences.
Then:

- Slot = span / (kernels - 1): kernel plus gap per kernel. It uses only device
  events, not the profiler's timestamps. slot(device) - slot(cpu_only) is what
  recording device activity (PTI / CUPTI) adds per kernel, the number to compare
  across backends; slot(device) - slot(off) is what the whole profiler adds,
  including the CPU-side recording of the ops.
- Real gap = (span - kernel time) / (kernels - 1). The kernel time is the sum of
  the durations of the burst's kernels after the first, from the device-mode
  trace of the same repeat. It splits the slot into kernel and gap, but it
  relies on the trace's kernel durations and assumes the profiler does not
  change them, so it is not independent of the trace.
- The start event is recorded on the host between the first and the second
  launch, so the first of the n-1 gaps also holds the cost of recording it (on
  the host in the `launch` variant, and on the device, where an event record is
  a queue command). The trace gap includes it in the same way, and spread over
  n-1 gaps it is small at burst 100 and negligible at 1000.
- Trace gap = start of a kernel minus end of the previous one in the device-mode
  trace, over the same n-1 gaps: the mean per step (median over steps) and the
  p90 over all gaps. That is the gap a user sees in the trace.
- Trace error = (span - span of the same kernels in the trace) / (kernels - 1),
  per step: how much time per gap the trace leaves out compared with the device
  events (negative: the trace shows more). Near zero means the trace keeps the
  burst's total timing; it cannot tell whether kernel time and gap time are
  split correctly inside the trace. It is shown for `queued` only, where the span
  edges are tied to the kernels.
- Launch = host time per launch in the burst loop (it includes one event record
  per burst, spread over the burst).

Only Kineto `kernel` activities are counted; sync records and step annotations
in the trace are skipped. Each kernel is assigned to the profiler step in which
the host launched it (through the runtime or driver launch event with the same
correlation id), and every step must hold exactly the expected kernels. `cpu_only` must
record none.

**How to use it.** It runs as part of `runner.py run` (see below). Useful
options:

```bash
# The bubble scenario adds a few minutes to a run; --bubble none skips it.
python runner.py run --shapes shapes.json --out results/xpu --bubble 100,1000 \
    --bubble-ops add,gemm,fill --bubble-variants launch,queued --head-us-per-kernel 60
```

To benchmark your own kernels, add an `Op` to `ops.py` (its `setup` returns the
callable; the bubble scenario uses `knob_min` and the first dtype the device
supports) and list its name in `--bubble-ops`. Each bubble op must launch
exactly one kernel per call; ops that don't (copies such as `h2d` are recorded
as memcpy, not as a kernel) set `one_kernel=False` in `ops.py` and are rejected
by `--bubble-ops`. The benchmark also stops with an error if a step of the trace
does not hold one kernel per launch. A single process can also be run directly:

```bash
python bench.py --device-type xpu --mode device --bubble 100 --queued \
    --schedule 10,5,5,200 --out bubble.json
```

**How to read it.** In the report's "Kernel bubbles" table, compare `slot`
across `off / cpu_only / device` within a row: `cpu_only` minus `off` is the
cost of recording the ops on the CPU, `device` minus `cpu_only` the cost of
recording device activity. In `launch` rows it follows the `launch` column (host cost per
kernel). In `queued` rows the `off` gap is the device's own scheduling gap, and
the increase in `device` mode is what the profiler adds on the device side. With
two result dirs the report also lists, per variant and burst, the time per
kernel added by device activity and by the whole profiler on each backend, and
the trace error.

## Run on XPU

```bash
cd test/profiling/profiler_overhead
python runner.py calibrate --out shapes.json          # once, on XPU
python runner.py run --shapes shapes.json --out results/xpu --time-budget 90
python report.py results/xpu -o report/
```

`runner.py run` prints a runtime estimate and stops if it exceeds
`--time-budget` (minutes, default 30). Use `--quick`, `--repeats N` or
`--ops add,gemm` for shorter runs. `--quick` is meant for smoke runs: its
numbers can differ from the full schedule because the device-mode cost is not
constant over a session. For example, on XPU (PTI 1.3.0) the host cost of an h2d
copy drops by about 4 us after the first ~3000 copies of a session, so `--quick`
h2d overheads come out 3-6 us higher than with the full schedule. A bench process that runs longer than
`--process-timeout` (minutes, default 30), fails or is interrupted (Ctrl-C)
stops the run, and so does SIGTERM (e.g. a pod eviction); `results.json` is
saved before every bench process and at the stop, so the finished runs stay
usable and the report marks the run as partial.

## Run on CUDA

Copy `shapes.json` from the XPU run, then:

```bash
python runner.py run --shapes shapes.json --out results/cuda --time-budget 90
python report.py results/xpu results/cuda -o report/
```

The backend is auto-detected (`--device-type` overrides it). Select the GPU
with `CUDA_VISIBLE_DEVICES` / `ZE_AFFINITY_MASK`.

### Guards for a different device

Before any profiled run, every imported shape is checked on the device under
test:

- buffers must fit in `--mem-fraction` (default 0.25) of free device / host memory,
- kernel time must be below `--max-call-us` (default 2000),
- an unsupported dtype falls back to the next one (bf16 -> fp16 -> fp32 for gemm).

Shapes that fail are skipped and the report shows why. With `--step-down`,
the largest smaller calibration point that passes and is still above the next
smaller size class is used instead and flagged.
`--match time` calibrates on the device under test instead of importing shapes.

## Kubernetes

- Use a pod with integer CPU requests equal to limits (Guaranteed QoS). With the
  static CPU manager policy the pod gets exclusive cores; set `--cpus` to the
  cores the pod owns (`taskset -p $$` shows them), or `--cpus none`.
- Request 1 GPU.
- The report lists the cgroup CPU quota and flags it as a caveat when it is not
  `max`.

Example:

```bash
kubectl cp shapes.json <pod>:/workspace/torch-xpu-ops/test/profiling/profiler_overhead/
kubectl exec <pod> -- bash -c "cd /workspace/torch-xpu-ops/test/profiling/profiler_overhead && \
    python runner.py run --shapes shapes.json --out results/cuda --cpus none --time-budget 90"
kubectl cp <pod>:/workspace/torch-xpu-ops/test/profiling/profiler_overhead/results/cuda results/cuda
```

## Output

Each result dir has `env.json` (host, device, driver, torch, profiler libraries),
`shapes.json`, `results.json` (pre-flight decisions and every repeat), and
`raw/` + `logs/` per process.

`report.py` writes `report.md`, `results.csv`, `bubble.csv` (all bubble metrics,
including p90/p99) and `overhead_vs_device_time.png`:

1. Setup: both environments side by side, with mismatches listed as caveats.
2. Summary: isolated overhead per op and size, and the largest difference
   between the backends (with one result dir: the largest overhead).
3. Isolated kernels: device time, host latency in both modes, overhead (us, %),
   spread over repeats, wall/step overhead, flush time.
4. Ordering effects: overhead per size in each ordering vs isolated; bold cells
   differ from isolated by more than 2x the isolated spread.
5. XPU vs CUDA: matched cases with the overhead ratio.
6. Kernel bubbles: per backend, variant and burst length the launch cost, slot
   and real gap per mode, the trace gap and (queued) the trace error, plus the
   time per kernel added by device activity and by the whole profiler on each
   backend.
7. Charts and the commands to reproduce.

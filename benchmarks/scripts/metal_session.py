#!/usr/bin/env python3
"""Controlled Metal GEMM measurement sessions on an Apple-silicon laptop.

The GPU rate of a MacBook moves by up to 3x between runs (power and thermal
state), so a single bench_gemm_metal run is not publishable data. This
script runs bench_gemm_metal under a fixed protocol, logs the GPU clock and
power next to it, and accepts or rejects the result:

  1. Preflight: AC power, High Power mode (where the model has it), no Low
     Power Mode, quiet machine (1-minute load average), no thermal warning.
  2. GPU clock, power and thermal pressure logged with `powermetrics` every
     200 ms for the whole run (needs root: run `sudo -v` first).
  3. Warm-up: a sustained GEMM load until the GPU reaches steady state, so
     every session measures the sustained rate, not a cold boost.
  4. S sessions back to back, each R randomly interleaved repetitions of
     every row, the FMA peak and MPS included, so "% of peak" and "% of MPS"
     come from the same thermal state as the kernel.
  5. Acceptance. Required (the result reproduces):
       - at least --min-sessions sessions, with the GPU clock logged,
       - every row's session medians agree (max/min - 1 <= --max-session-spread),
       - no thermal pressure above Moderate (Heavy, Trapping, Sleeping).
     Reported as warnings, rejected only with --strict:
       - a row's spread within a session (CV) > --max-cv,
       - a row's GPU clock moving > --max-clock-span across its repetitions,
       - Moderate thermal pressure.
     Why the split: on an M4 Max under sustained 55-70 W GEMM load the GPU
     dips briefly below its top clock (power limit) in every run, and
     Moderate thermal pressure did not slow repetitions down (2026-12-01
     session, docs/experiments/metal-m4). Those dips widen a row's CV but
     not its median, which is what the session-agreement check tests.
     The clock each row ran at is reported next to the FMA peak's clock.

Output (default out/metal-session-<time>/, gitignored): the bench JSON of
each session, powermetrics.plist, gpu_samples.csv (the clock, busy share,
power and thermal pressure of every sample), environment.txt, summary.json
and report.md. Exit status 0 when every check passes, 1 otherwise.

Usage:
    python3 benchmarks/scripts/metal_session.py check
    sudo -v && python3 benchmarks/scripts/metal_session.py run
    python3 benchmarks/scripts/metal_session.py analyze out/metal-session-<time>
    python3 benchmarks/scripts/metal_session.py capture        # .gputrace per level
    python3 benchmarks/scripts/metal_session.py counters       # Instruments GPU counters per level

Standard library only. The thresholds are protocol choices, set on the
command line; defaults are what the article's data must meet.
"""
import argparse
import datetime as dt
import json
import os
import plistlib
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from bisect import bisect_right
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BENCH = REPO / "build" / "benchmarks" / "bench_gemm_metal"
LEVELS = ["MetalNaive", "MetalTiled", "MetalRegTile", "MetalSimd", "MetalSimdTg", "MetalSimdTgF16",
          "MetalMps", "MetalMpsF16"]
DEFAULT_FILTER = "^((" + "|".join(LEVELS) + r")/f32/N=(256|1024|2048|4096|8192)|MetalFmaPeak/(f32|f16))(/|$)"
WARMUP_FILTER = "^MetalMps/f32/N=4096(/|$)"
CAPTURE_SIZE = 4096
CAPTURE_ROWS = LEVELS[:6] + ["MetalVariant/gemm_reg_tile_128x64_8x8", "MetalVariant/gemm_reg_tile_64x64_4x4"]
# family:N rows for `counters`: every level at N = 4096, the Level 2 tile variants, and
# Levels 3 and 4 at N = 8192, where staging overtakes direct loads.
COUNTER_ROWS = [f"{f}:4096" for f in LEVELS[:6]] + [
    "MetalVariant/gemm_reg_tile_64x64_4x4:4096", "MetalVariant/gemm_reg_tile_128x64_8x8:4096",
    "MetalSimd:8192", "MetalSimdTg:8192", "MetalMps:4096"]
# Counters shown in counters.md (all of them go to counters.csv).
KEY_COUNTERS = ["Kernel Occupancy", "Compute SIMD Groups Inflight", "F32 Utilization", "F32 Limiter",
                "Instruction Throughput Limiter", "L1 Register Residency", "L1 Threadgroup Residency",
                "Buffer L1 Miss Rate", "L1 Cache Utilization", "Last Level Cache Utilization",
                "GPU Read Bandwidth"]


# ---------------------------------------------------------------------------
# Environment and preflight
# ---------------------------------------------------------------------------

def sh(*cmd):
    """stdout of a command, or '' if it fails or does not exist."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def power_source():
    m = re.search(r"Now drawing from '([^']+)'", sh("pmset", "-g", "batt"))
    return m.group(1) if m else "unknown"


def ac_powermode():
    """powermode of the AC profile (0 automatic, 1 Low Power, 2 High Power), or None."""
    ac = sh("pmset", "-g", "custom").split("AC Power:")[-1]
    m = re.search(r"^\s*powermode\s+(\d+)", ac, re.M)
    return int(m.group(1)) if m else None


def has_high_power_mode():
    """True if pmset lists High Power mode among the AC capabilities."""
    return "highpowermode" in sh("pmset", "-g", "cap").split("Battery Power:")[0]


def load_1min():
    return os.getloadavg()[0]


def thermal_warning():
    """'' when pmset records no thermal or performance warning, else its text."""
    out = sh("pmset", "-g", "therm")
    lines = [l for l in out.splitlines() if l.strip() and "No " not in l and "Note:" not in l]
    return "; ".join(lines)


def preflight(args):
    """List of (ok, message). Battery and Low Power Mode are hard failures."""
    checks = []
    src = power_source()
    checks.append((src == "AC Power" or args.allow_battery, f"power source: {src} (need AC Power)"))
    mode = ac_powermode()
    checks.append((mode != 1, f"Low Power Mode on AC: {'on' if mode == 1 else 'off'}"))
    if has_high_power_mode():
        checks.append((mode == 2 or args.allow_battery,
                       f"AC powermode: {mode} (need 2, High Power: `sudo pmset -c powermode 2`)"))
    else:
        checks.append((True, f"AC powermode: {mode} (no High Power mode on this model)"))
    la = load_1min()
    checks.append((la <= args.max_load, f"1-minute load average: {la:.2f} (need <= {args.max_load})"))
    warn = thermal_warning()
    checks.append((not warn, f"thermal warning: {warn or 'none'}"))
    if not args.no_powermetrics:
        cached = subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
        checks.append((cached, "sudo for powermetrics: " + ("cached" if cached else "not cached, run `sudo -v`")))
    bench = Path(args.bench)
    checks.append((bench.is_file(), f"benchmark binary: {bench}"))
    return checks


def environment_text(args):
    parts = [
        f"date: {dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"git: {sh('git', '-C', str(REPO), 'rev-parse', 'HEAD').strip()}"
        f"{' (dirty)' if sh('git', '-C', str(REPO), 'status', '--porcelain', '--untracked-files=no').strip() else ''}",
        f"model: {sh('sysctl', '-n', 'hw.model').strip()}",
        f"chip: {sh('sysctl', '-n', 'machdep.cpu.brand_string').strip()}",
        sh("sw_vers").strip(),
        f"power source: {power_source()}",
        f"load average: {' '.join(f'{x:.2f}' for x in os.getloadavg())}",
        f"arguments: {' '.join(sys.argv)}",
        "--- pmset -g", sh("pmset", "-g").strip(),
        "--- pmset -g therm", sh("pmset", "-g", "therm").strip(),
    ]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# powermetrics
# ---------------------------------------------------------------------------

def start_powermetrics(path, interval_ms):
    cmd = ["sudo", "-n", "powermetrics", "--samplers", "gpu_power,thermal", "-i", str(interval_ms),
           "-f", "plist", "-o", str(path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    time.sleep(1.5)
    if proc.poll() is not None:
        raise SystemExit(f"powermetrics exited: {proc.stderr.read().decode().strip()}")
    return proc


def stop_powermetrics(proc):
    # powermetrics runs as root: signal it through sudo, then wait for the flush.
    subprocess.run(["sudo", "-n", "pkill", "-INT", "-P", str(proc.pid)], capture_output=True)
    try:
        proc.send_signal(signal.SIGINT)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        subprocess.run(["sudo", "-n", "pkill", "-KILL", "-P", str(proc.pid)], capture_output=True)


def find_key(obj, key):
    """First value of `key` anywhere in a nested plist."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        obj = list(obj.values())
    if isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def load_powermetrics(path):
    """Samples [(t_mid, freq_mhz, power_w, thermal)] with Unix-time midpoints.

    powermetrics writes one plist per sample, NUL-separated. Its timestamps
    have one-second resolution, so sample times are rebuilt from the first
    timestamp plus the cumulative elapsed_ns of the samples.
    """
    if not path.is_file():
        return load_samples_csv(path.with_name("gpu_samples.csv"))
    samples, t = [], None
    for chunk in path.read_bytes().split(b"\0"):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            p = plistlib.loads(chunk)
        except Exception:
            continue
        elapsed = (p.get("elapsed_ns") or 0) / 1e9
        if t is None:
            ts = p.get("timestamp")
            t = ts.replace(tzinfo=dt.timezone.utc).timestamp() - elapsed if ts else 0.0
        gpu = p.get("gpu", {})
        freq = gpu.get("freq_hz", find_key(p, "freq_hz"))
        idle = gpu.get("idle_ratio")
        energy = gpu.get("gpu_energy", find_key(p, "gpu_energy"))  # mJ over the sample
        power = energy / 1e3 / elapsed if energy is not None and elapsed else None
        thermal = p.get("thermal_pressure", find_key(p, "thermal_pressure"))
        # gpu.freq_hz is the residency-weighted active frequency, in MHz despite its
        # name (1567.36 at the 1578 MHz top DVFS state on M4 Max, macOS 26).
        # Accept true Hz too, should a later macOS fix the unit.
        freq_mhz = None if not freq else freq / 1e6 if freq > 1e5 else freq
        samples.append({"t": t + elapsed / 2, "freq_mhz": freq_mhz,
                        "busy": None if idle is None else 1 - idle, "power_w": power, "thermal": thermal})
        t += elapsed
    return samples


def load_samples_csv(path):
    """Samples from gpu_samples.csv, for output directories kept without the raw plist."""
    if not path.is_file():
        return []
    num = lambda v: float(v) if v else None
    with path.open() as f:
        next(f)
        return [{"t": float(t), "freq_mhz": num(fr), "busy": num(b), "power_w": num(w), "thermal": th or None}
                for t, fr, b, w, th in (line.rstrip("\n").split(",") for line in f)]


def write_samples_csv(path, samples):
    """Every powermetrics sample as CSV: Unix time, MHz, busy share, W, thermal pressure."""
    with path.open("w") as f:
        f.write("t_unix,freq_mhz,busy,power_w,thermal\n")
        for x in samples:
            cells = [f"{x['t']:.3f}"] + ["" if x[k] is None else f"{x[k]:.3f}".rstrip("0").rstrip(".")
                                         for k in ("freq_mhz", "busy", "power_w")] + [str(x["thermal"] or "")]
            f.write(",".join(cells) + "\n")


def window_stats(samples, t0, t1):
    """Clock and power over [t0, t1], from samples where the GPU was busy."""
    inside = [s for s in samples if t0 <= s["t"] <= t1]
    busy = [s for s in inside if s["freq_mhz"] and (s["busy"] is None or s["busy"] > 0.5)]
    if not busy:
        return None
    pw = [s["power_w"] for s in busy if s["power_w"] is not None]
    return {"freq_mhz": statistics.median(s["freq_mhz"] for s in busy),
            "power_w": statistics.median(pw) if pw else None,
            "thermal": sorted({str(s["thermal"]) for s in inside if s["thermal"] is not None}),
            "samples": len(busy)}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_bench(cmd, out, **kw):
    """Run bench_gemm_metal; fail if it wrote no results (an unmatched filter exits 0)."""
    subprocess.run(cmd, check=True, **kw)
    if not out.is_file() or not out.read_text().strip() or not json.loads(out.read_text())["benchmarks"]:
        raise SystemExit(f"no benchmark matched: {cmd[1]}")


def bench_cmd(args, flt, out, reps, min_time):
    return [str(args.bench), f"--benchmark_filter={flt}", f"--benchmark_repetitions={reps}",
            f"--benchmark_min_time={min_time}", "--benchmark_enable_random_interleaving=true",
            "--benchmark_report_aggregates_only=false", f"--benchmark_out={out}",
            "--benchmark_out_format=json", "--benchmark_format=console"]


def wait_for_load(args):
    """Poll until the 1-minute load average is <= --max-load, for up to --wait seconds."""
    deadline = time.time() + args.wait
    while load_1min() > args.max_load and time.time() < deadline:
        print(f"  waiting: load average {load_1min():.2f} > {args.max_load}", flush=True)
        subprocess.run(["sudo", "-n", "-v"], capture_output=True)  # keep the sudo timestamp alive
        time.sleep(15)


def run(args):
    if args.wait:
        wait_for_load(args)
    checks = preflight(args)
    for ok, msg in checks:
        print(("  ok   " if ok else "  FAIL ") + msg)
    if not all(ok for ok, _ in checks) and not args.force:
        raise SystemExit("preflight failed (use --force to run anyway; the report will say so)")

    out = Path(args.out or REPO / "out" / f"metal-session-{dt.datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.txt").write_text(environment_text(args))
    (out / "preflight.json").write_text(json.dumps([{"ok": ok, "check": m} for ok, m in checks], indent=1))
    print(f"output: {out}")

    pm = None if args.no_powermetrics else start_powermetrics(out / "powermetrics.plist", args.interval_ms)
    log = []
    try:
        if args.warmup > 0:
            print(f"warm-up: {args.warmup} s of {WARMUP_FILTER}")
            t0 = time.time()
            run_bench(bench_cmd(args, WARMUP_FILTER, out / "warmup.json", 1, f"{args.warmup}s"),
                      out / "warmup.json", stdout=subprocess.DEVNULL)
            log.append({"phase": "warmup", "t0": t0, "t1": time.time()})
        for s in range(args.sessions):
            if s and args.cooldown:
                time.sleep(args.cooldown)
            print(f"session {s + 1}/{args.sessions}")
            t0 = time.time()
            run_bench(bench_cmd(args, args.filter, out / f"session_{s + 1}.json", args.repetitions,
                                args.min_time), out / f"session_{s + 1}.json")
            log.append({"phase": f"session_{s + 1}", "t0": t0, "t1": time.time(),
                        "load_after": os.getloadavg()[0]})
    finally:
        if pm:
            stop_powermetrics(pm)
        (out / "phases.json").write_text(json.dumps(log, indent=1))
    return analyze(out, args)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def load_session(path):
    """{row: [repetition dicts]} from one bench JSON (aggregates dropped)."""
    rows = {}
    for b in json.loads(path.read_text())["benchmarks"]:
        if b.get("run_type") != "iteration" or "error_occurred" in b or b.get("skipped"):
            continue
        name = b["run_name"].removesuffix("/manual_time").removesuffix("/iterations:1")
        rows.setdefault(name, []).append(b)
    return rows


def cv(xs):
    return statistics.stdev(xs) / statistics.mean(xs) if len(xs) > 1 else 0.0


def analyze(out, args):
    out = Path(out)
    sessions = sorted(out.glob("session_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    if not sessions:
        raise SystemExit(f"no session_*.json in {out}")
    samples = load_powermetrics(out / "powermetrics.plist")
    data = [load_session(p) for p in sessions]
    names = sorted({n for d in data for n in d}, key=lambda n: (n.split("/")[0], len(n), n))

    rows, failures, warnings = [], [], []
    hard_thermal = lambda t: t.lower() not in ("nominal", "moderate")
    for name in names:
        per = []
        for si, d in enumerate(data):
            reps = d.get(name, [])
            # TFLOP/s: GEMM rows report a flop/s rate counter, the FMA peak its GFLOP/s value.
            scale = 1e3 if name.startswith("MetalFmaPeak/") else 1e12
            g = [r["GFLOP/s"] / scale for r in reps]
            clocks = [w for r in reps if "t_begin" in r
                      for w in [window_stats(samples, r["t_begin"], r["t_end"])] if w]
            per.append({"session": si + 1, "n": len(g),
                        "median": statistics.median(g) if g else None, "cv": cv(g) if g else None,
                        "freq": [c["freq_mhz"] for c in clocks], "power": [c["power_w"] for c in clocks
                                                                            if c["power_w"] is not None],
                        "thermal": sorted({t for c in clocks for t in c["thermal"]})})
        meds = [p["median"] for p in per if p["median"]]
        freqs = [f for p in per for f in p["freq"]]
        row = {"name": name, "sessions": per,
               "median": statistics.median(meds) if meds else None,
               "session_spread": (max(meds) / min(meds) - 1) if len(meds) > 1 else None,
               "max_cv": max((p["cv"] for p in per if p["cv"] is not None), default=None),
               "freq_mhz": statistics.median(freqs) if freqs else None,
               "clock_span": (max(freqs) / min(freqs) - 1) if len(freqs) > 1 else None,
               "power_w": statistics.median([w for p in per for w in p["power"]]) if any(p["power"] for p in per)
               else None,
               "thermal": sorted({t for p in per for t in p["thermal"]})}
        rows.append(row)

        def check(cond, what, hard=True):
            if not cond:
                (failures if hard or args.strict else warnings).append(f"{name}: {what}")
        if row["session_spread"] is not None:
            check(row["session_spread"] <= args.max_session_spread,
                  f"session medians differ {row['session_spread']:.1%} > {args.max_session_spread:.0%}")
        check(not any(hard_thermal(t) for t in row["thermal"]), f"thermal pressure {', '.join(row['thermal'])}")
        if row["max_cv"] is not None:
            check(row["max_cv"] <= args.max_cv, f"CV {row['max_cv']:.1%} > {args.max_cv:.0%}", hard=False)
        if row["clock_span"] is not None:
            check(row["clock_span"] <= args.max_clock_span,
                  f"GPU clock moved {row['clock_span']:.1%} > {args.max_clock_span:.0%}", hard=False)
        check(all(t.lower() == "nominal" for t in row["thermal"]),
              f"thermal pressure {', '.join(row['thermal'])}", hard=False)

    if len(sessions) < args.min_sessions:
        failures.append(f"{len(sessions)} sessions < {args.min_sessions}")
    if not samples:
        failures.append("no powermetrics samples: clock and thermal state unverified")
    pre = out / "preflight.json"
    if pre.is_file():
        failures += [f"preflight: {c['check']}" for c in json.loads(pre.read_text()) if not c["ok"]]

    summary = {"output": str(out), "sessions": len(sessions), "powermetrics_samples": len(samples),
               "thresholds": {"max_cv": args.max_cv, "max_session_spread": args.max_session_spread,
                              "max_clock_span": args.max_clock_span, "min_sessions": args.min_sessions,
                              "strict": args.strict},
               "accepted": not failures, "failures": failures, "warnings": warnings, "rows": rows}
    if (out / "powermetrics.plist").is_file():
        write_samples_csv(out / "gpu_samples.csv", samples)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text(report(summary))
    print(report(summary))
    return 0 if not failures else 1


def report(s):
    peak = next((r for r in s["rows"] if r["name"] == "MetalFmaPeak/f32"), None)
    fmt = lambda x, f: "—" if x is None else f.format(x)
    lines = [f"# Metal session report", "",
             f"**{'ACCEPTED' if s['accepted'] else 'REJECTED'}** · {s['sessions']} sessions · "
             f"{s['powermetrics_samples']} powermetrics samples · `{s['output']}`", "",
             "| Row | TFLOP/s (median of sessions) | % of FMA peak | Session spread | Max CV | GPU MHz | "
             "Clock span | % of FMA-peak clock | GPU W | Thermal |",
             "|---|--:|--:|--:|--:|--:|--:|--:|--:|---|"]
    for r in s["rows"]:
        rel = (r["freq_mhz"] / peak["freq_mhz"]) if peak and peak["freq_mhz"] and r["freq_mhz"] else None
        pct = (r["median"] / peak["median"]) if peak and peak["median"] and r["median"] else None
        lines.append(f"| `{r['name']}` | {fmt(r['median'], '{:.2f}')} | {fmt(pct, '{:.0%}')} | "
                     f"{fmt(r['session_spread'], '{:.1%}')} | "
                     f"{fmt(r['max_cv'], '{:.1%}')} | {fmt(r['freq_mhz'], '{:.0f}')} | "
                     f"{fmt(r['clock_span'], '{:.1%}')} | {fmt(rel, '{:.0%}')} | {fmt(r['power_w'], '{:.1f}')} | "
                     f"{', '.join(r['thermal']) or '—'} |")
    lines += ["", "Thresholds: " + ", ".join(f"{k} {v}" for k, v in s["thresholds"].items()), ""]
    if s["failures"]:
        lines += ["## Failed checks", ""] + [f"- {f}" for f in s["failures"]] + [""]
    if s.get("warnings"):
        lines += ["## Warnings (reported, not rejected; --strict rejects them)", ""] + \
                 [f"- {w}" for w in s["warnings"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# GPU capture for Xcode
# ---------------------------------------------------------------------------

def capture(args):
    """One .gputrace per row: the benchmark's first (untimed, single-GEMM)
    command buffer, written by gemm_metal.mm when HPC_METAL_CAPTURE is set."""
    out = Path(args.out or REPO / "out" / f"metal-capture-{dt.datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    for row in args.rows or CAPTURE_ROWS:
        name = f"{row}/f32/N={args.size}"
        trace = out / (row.replace("/", "_") + f"_N{args.size}.gputrace")
        if trace.exists():
            shutil.rmtree(trace)
        env = dict(os.environ, MTL_CAPTURE_ENABLED="1", HPC_METAL_CAPTURE=str(trace))
        print(f"capturing {name} -> {trace}")
        subprocess.run([str(args.bench), f"--benchmark_filter=^{re.escape(name)}(/|$)",
                        "--benchmark_min_time=1x"], env=env, check=True, stdout=subprocess.DEVNULL)
        if not trace.exists():
            raise SystemExit(f"no trace written for {name} (does the benchmark exist? --benchmark_list_tests)")
    print(f"\nOpen each trace in Xcode, then Profile (the clock icon) for per-pipeline occupancy,\n"
          f"limiters, register and spill statistics. Traces: {out}")
    return 0


# ---------------------------------------------------------------------------
# GPU counters with Instruments (xctrace)
# ---------------------------------------------------------------------------
#
# `xctrace record` with a Metal System Trace template whose Metal GPU Counters
# instrument has a counter set chosen (Instruments: select the track, pick
# the counter set, File > Save as Template) records the counters as a
# time series for the whole GPU. Each row is recorded alone, and the
# counters are averaged over the benchmark process's own compute slices
# (metal-gpu-intervals, top level), so idle gaps and setup are excluded.
#
# Two quirks of the export, found on macOS 26 / xctrace 26:
#  - Counter groups use different time bases (on an M4 Max counters 0-36
#    start near 7.3e6 s, the rest at the trace's own zero). Each group is
#    shifted so its first sample lines up with the trace's earliest one; the
#    shift is checked by finding where Kernel Occupancy best matches the
#    benchmark's compute slices, and reported (alignment_ms).
#  - The values table reuses cells by id/ref, so every cell is parsed.

XT_CELL = re.compile(r'<(event-time|uint32|uint64|fixed-decimal)(?: id="(\d+)")?(?: ref="(\d+)")?'
                     r'[^>]*?(?:/>|>([^<]*)</\1>)')


def xt_export(trace, schema, out):
    """Export one table of an .trace as XML to `out`."""
    xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
    with out.open("w") as f:
        subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath],
                       stdout=f, check=True)


def xt_rows(path):
    """Rows of a small exported table as dicts of raw values, resolving id/ref reuse."""
    ids, cols = {}, None

    def val(e):
        if "ref" in e.attrib:
            return ids[e.attrib["ref"]]
        kids = [val(k) for k in e]  # registers nested ids too
        if e.text and e.text.strip():
            v = e.text.strip()
        else:
            v = kids[0] if len(kids) == 1 else e.attrib.get("fmt", "")
        if "id" in e.attrib:
            ids[e.attrib["id"]] = v
        return v

    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "schema":
            cols = [c.findtext("mnemonic") for c in el.findall("col")]
        elif el.tag == "row":
            yield dict(zip(cols, (val(e) for e in el)))
            el.clear()


def xt_counter_values(path):
    """{counter id: [(t_ns, value)]} from the large gpu-counter-value table, streamed."""
    ids, data = {}, {}
    with path.open() as f:
        for line in f:
            at = line.find("<row>")
            if at < 0:
                continue
            vals = []
            for m in XT_CELL.finditer(line, at):
                _, i, ref, text = m.groups()
                v = ids[ref] if ref else text
                if i:
                    ids[i] = v
                vals.append(v)
            data.setdefault(int(vals[1]), []).append((int(vals[0]), float(vals[2])))
    return data


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def counter_summary(names, intervals, data):
    """Mean and median of every counter inside the benchmark's compute slices."""
    own = merge((int(r["start"]), int(r["start"]) + int(r["duration"])) for r in intervals
                if r["channel-name"] == "Compute" and r["event-depth"] == "0" and "bench_gemm" in r["process"])
    if not own:
        return None, None
    starts = [a for a, _ in own]

    def inside(t):
        k = bisect_right(starts, t) - 1
        return k >= 0 and t <= own[k][1]

    # Other processes' GPU time overlapping ours (they share the counters).
    other = merge((int(r["start"]), int(r["start"]) + int(r["duration"])) for r in intervals
                  if "bench_gemm" not in r["process"])
    overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in own for c, d in other
                  if c < b and d > a)
    own_ns = sum(b - a for a, b in own)

    # Align counter groups (first timestamps more than 1 s apart) to the earliest.
    first = {c: v[0][0] for c, v in data.items() if v}
    ref = min(first.values())
    shift = {c: (t0 - ref if t0 - ref > 1e9 else 0) for c, t0 in first.items()}
    # The first-sample match is usually right, but can be off by a lot (seen: all
    # shader-core counters at 0 for a kernel running at 86% of peak). Check it by
    # where Kernel Occupancy lines up with our compute slices: score = mean inside -
    # mean outside. If the match scores >= 5 points, only refine it within +-5 ms.
    # Otherwise search +-3 s in 5 ms steps and take the smallest shift within 5% of
    # the best score: with GEMMs back to back the score is nearly flat across the
    # busy stretch, so a plain argmax can wander by hundreds of ms. A row whose final
    # score stays below 5 is flagged (alignment_ok false) rather than trusted.
    occ = next((c for c, n in names.items() if n == "Kernel Occupancy"), None)
    alignment_ms, scores, ok = 0.0, None, True
    if occ in data and shift.get(occ):
        series = data[occ]

        def score(extra_ns, stride):
            i, o = [], []
            for t, v in series[::stride]:
                (i if inside(t - shift[occ] - extra_ns) else o).append(v)
            return (statistics.fmean(i) if i else 0) - (statistics.fmean(o) if o else 0)

        at0 = score(0, 3)
        c_best = 0
        if at0 < 5.0:
            coarse_stride = max(1, len(series) // 4000)
            coarse = {d: score(d * 5_000_000, coarse_stride) for d in range(-600, 601)}
            top = max(coarse.values())
            c_best = min((d for d, v in coarse.items() if v >= top - 0.05 * abs(top)), key=abs)
        fine = {c_best * 20 + d: score((c_best * 20 + d) * 250_000, 3) for d in range(-20, 21)}
        f_best = max(fine, key=fine.get)
        alignment_ms = f_best * 0.25
        ok = fine[f_best] >= 5.0  # occupancy points inside vs outside our slices
        scores = {"at_0": at0, "best": fine[f_best], "best_ms": alignment_ms}
        for c in shift:
            if shift[c]:
                shift[c] += f_best * 250_000

    out = {}
    for c, series in data.items():
        vals = [v for t, v in series if inside(t - shift[c])]
        if vals:
            out[names.get(c, str(c))] = {"mean": statistics.fmean(vals), "median": statistics.median(vals),
                                         "samples": len(vals)}
    return out, {"gemm_ms": own_ns / 1e6, "other_process_overlap": overlap / own_ns if own_ns else None,
                 "alignment_ms": alignment_ms, "alignment_scores": scores, "alignment_ok": ok}


def counters(args):
    template = Path(args.template).expanduser()
    if not template.is_file():
        raise SystemExit(f"no template {template}")
    out = Path(args.out or REPO / "out" / f"metal-counters-{dt.datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.txt").write_text(environment_text(args) + f"template: {template}\n")
    tmp = out / "tmp"
    saved = out / "counters.json"
    results = json.loads(saved.read_text()) if saved.is_file() else {}
    for spec in args.rows or COUNTER_ROWS:
        if spec in results and not args.redo:
            print(f"have {spec}, skipping (--redo to re-record)")
            continue
        family, n = spec.rsplit(":", 1)
        name = f"{family}/f32/N={n}"
        trace = tmp / (spec.replace("/", "_").replace(":", "_N") + ".trace")
        best = None
        for attempt in (1, 2, 3):  # retry a missed recording, or one with other GPU work in it
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            print(f"recording {name}" + (" (retry)" if attempt > 1 else ""), flush=True)
            subprocess.run(["xcrun", "xctrace", "record", "--template", str(template), "--output", str(trace),
                            "--launch", "--", str(args.bench), f"--benchmark_filter=^{re.escape(name)}(/|$)",
                            f"--benchmark_min_time={args.min_time}"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("  exporting", flush=True)
            for schema in ("gpu-counter-info", "metal-gpu-intervals", "gpu-counter-value"):
                xt_export(trace, schema, tmp / f"{schema}.xml")
            names = {int(r["counter-id"]): r["name"] for r in xt_rows(tmp / "gpu-counter-info.xml")}
            if not names:
                raise SystemExit("the trace has no GPU counters: choose a counter set in the template")
            summary, meta = counter_summary(names, list(xt_rows(tmp / "metal-gpu-intervals.xml")),
                                            xt_counter_values(tmp / "gpu-counter-value.xml"))
            if summary is None:
                print("  no compute slices of the benchmark in this recording", flush=True)
                continue
            print(f"  {meta['gemm_ms']:.0f} ms of GEMM, other-process overlap {meta['other_process_overlap']:.1%}, "
                  f"alignment {meta['alignment_ms']} ms ({'ok' if meta['alignment_ok'] else 'POOR'})", flush=True)
            key = (not meta["alignment_ok"], meta["other_process_overlap"])
            if best is None or key < best[0]:
                best = (key, summary, meta)
            if meta["alignment_ok"] and meta["other_process_overlap"] <= args.max_overlap:
                break
        if best is None:
            raise SystemExit(f"no compute slices of bench_gemm_metal in three recordings of {name}")
        _, summary, meta = best
        results[spec] = {"benchmark": name, **meta, "counters": summary}
        saved.write_text(json.dumps(results, indent=1))
        if args.keep_traces:
            shutil.move(str(trace), out / trace.name)
        shutil.rmtree(tmp)
    with (out / "counters.csv").open("w") as f:
        f.write("row,counter,mean,median,samples\n")
        for spec, r in results.items():
            for cname, v in r["counters"].items():
                f.write(f'{spec},"{cname}",{v["mean"]:.4f},{v["median"]:.4f},{v["samples"]}\n')
    md = ["# Metal GPU counters", "",
          "Means over each benchmark's own compute slices; percentages unless noted.", "",
          "| Row | GEMM ms | Other GPU work | Aligned | " + " | ".join(KEY_COUNTERS) + " |",
          "|---|--:|--:|---|" + "--:|" * len(KEY_COUNTERS)]
    for spec, r in results.items():
        cells = [f"{r['counters'][k]['mean']:.1f}" if k in r["counters"] else "—" for k in KEY_COUNTERS]
        md.append(f"| `{spec}` | {r['gemm_ms']:.0f} | {r['other_process_overlap']:.0%} | "
                  f"{'yes' if r.get('alignment_ok', True) else 'POOR'} | " + " | ".join(cells) + " |")
    (out / "counters.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\noutput: {out}")
    return 0


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bench", default=str(DEFAULT_BENCH), help="bench_gemm_metal binary")
        p.add_argument("--out", help="output directory (default: out/metal-*-<time>)")

    def thresholds(p):
        p.add_argument("--max-cv", type=float, default=0.03, help="max CV of a row within a session")
        p.add_argument("--max-session-spread", type=float, default=0.05, help="max max/min-1 of session medians")
        p.add_argument("--max-clock-span", type=float, default=0.03, help="max max/min-1 of a row's GPU clock")
        p.add_argument("--min-sessions", type=int, default=3)
        p.add_argument("--strict", action="store_true", help="reject on CV, clock span and Moderate thermal too")

    def pre(p):
        p.add_argument("--max-load", type=float, default=2.0, help="max 1-minute load average")
        p.add_argument("--allow-battery", action="store_true", help="smoke tests only: skip AC/powermode checks")
        p.add_argument("--no-powermetrics", action="store_true", help="skip clock logging (fails acceptance)")

    p = sub.add_parser("check", help="preflight only")
    common(p), pre(p)
    p = sub.add_parser("run", help="warm-up, sessions, analysis")
    common(p), pre(p), thresholds(p)
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--repetitions", type=int, default=10)
    p.add_argument("--min-time", default="1s", help="--benchmark_min_time per repetition")
    p.add_argument("--warmup", type=int, default=60, help="seconds of sustained GEMM before session 1")
    p.add_argument("--cooldown", type=int, default=0, help="seconds idle between sessions")
    p.add_argument("--filter", default=DEFAULT_FILTER, help="benchmark regex")
    p.add_argument("--interval-ms", type=int, default=200, help="powermetrics sample interval")
    p.add_argument("--force", action="store_true", help="run despite failed preflight (still reported)")
    p.add_argument("--wait", type=int, default=0, help="seconds to wait for the load average to settle")
    p = sub.add_parser("analyze", help="re-run the analysis of an output directory")
    p.add_argument("dir")
    thresholds(p)
    p = sub.add_parser("capture", help="Xcode GPU trace per level")
    common(p)
    p.add_argument("--size", type=int, default=CAPTURE_SIZE)
    p.add_argument("--rows", nargs="*", help=f"benchmark families (default: {' '.join(CAPTURE_ROWS)})")
    p = sub.add_parser("counters", help="Instruments GPU counters per level (xctrace)")
    common(p)
    p.add_argument("--template", default=str(Path(__file__).with_name("metal-counters.tracetemplate")),
                   help="Metal System Trace template with a GPU counter set chosen (default: the one in this "
                        "directory, Metal GPU Counters with the M4 Max's 52-counter set)")
    p.add_argument("--rows", nargs="*", help=f"family:N (default: {' '.join(COUNTER_ROWS)})")
    p.add_argument("--min-time", default="0.5s", help="--benchmark_min_time per row (trace size grows with it)")
    p.add_argument("--keep-traces", action="store_true", help="keep each .trace (~50-300 MB) in the output")
    p.add_argument("--redo", action="store_true", help="re-record rows already in counters.json")
    p.add_argument("--max-overlap", type=float, default=0.05,
                   help="re-record (up to 3 times) while other processes' GPU work overlaps more than this")
    args = ap.parse_args()

    if args.cmd == "check":
        checks = preflight(args)
        for ok, msg in checks:
            print(("  ok   " if ok else "  FAIL ") + msg)
        return 0 if all(ok for ok, _ in checks) else 1
    if args.cmd == "run":
        return run(args)
    if args.cmd == "analyze":
        return analyze(args.dir, args)
    if args.cmd == "counters":
        return counters(args)
    return capture(args)


if __name__ == "__main__":
    sys.exit(main())

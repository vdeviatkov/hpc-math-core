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
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BENCH = REPO / "build" / "benchmarks" / "bench_gemm_metal"
LEVELS = ["MetalNaive", "MetalTiled", "MetalRegTile", "MetalSimd", "MetalSimdTg", "MetalSimdTgF16",
          "MetalMps", "MetalMpsF16"]
DEFAULT_FILTER = "^((" + "|".join(LEVELS) + r")/f32/N=(256|1024|2048|4096|8192)|MetalFmaPeak/(f32|f16))(/|$)"
WARMUP_FILTER = "^MetalMps/f32/N=4096(/|$)"
CAPTURE_SIZE = 4096
CAPTURE_ROWS = LEVELS[:6] + ["MetalVariant/gemm_reg_tile_128x64_8x8", "MetalVariant/gemm_reg_tile_64x64_4x4"]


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
    return capture(args)


if __name__ == "__main__":
    sys.exit(main())

"""Target-side driver; depends only on Python and the selected harness/tool."""
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

SUMMARY_PREFIX = "AKA_CASE_SUMMARY="

_PROFILE_METRIC_MAP = {
    "Duration": "duration",
    "Compute (SM) Throughput": "sm_throughput_pct",
    "Memory Throughput": "memory_throughput_pct",
    "DRAM Throughput": "dram_throughput_pct",
    "L1/TEX Hit Rate": "l1_hit_rate_pct",
    "L2 Hit Rate": "l2_hit_rate_pct",
    "Achieved Occupancy": "achieved_occupancy_pct",
    "Theoretical Occupancy": "theoretical_occupancy_pct",
    "Registers Per Thread": "registers_per_thread",
    "Static Shared Memory Per Block": "static_smem",
    "Dynamic Shared Memory Per Block": "dynamic_smem",
    "Local Memory Spilling": "local_spill",
    "Waves Per SM": "waves_per_sm",
    "Grid Size": "grid",
    "Block Size": "block",
}

_SASS_INST_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]+)")


def _parse_number(value: str):
    cleaned = value.strip().replace(",", "")
    try:
        num = float(cleaned)
    except ValueError:
        return value.strip()
    return int(num) if num.is_integer() else round(num, 3)


def _summarize_profile_csv(text: str) -> dict:
    """Parse `ncu --import ... --csv --page details` into a compact per-kernel digest."""
    rows = list(csv.DictReader(io.StringIO(text)))
    kernels: dict[tuple[str, str], dict] = {}
    for row in rows:
        name = (row.get("Kernel Name") or row.get("Name") or "").strip()
        inv_id = (row.get("ID") or "0").strip()
        metric = (row.get("Metric Name") or "").strip()
        value = (row.get("Metric Value") or "").strip()
        unit = (row.get("Metric Unit") or "").strip()
        if not name or not metric:
            continue
        entry = kernels.setdefault((inv_id, name), {"id": inv_id, "kernel": name})
        if row.get("Grid Size") and "grid" not in entry:
            entry["grid"] = row["Grid Size"].strip()
        if row.get("Block Size") and "block" not in entry:
            entry["block"] = row["Block Size"].strip()
        mapped = _PROFILE_METRIC_MAP.get(metric)
        if mapped:
            parsed = _parse_number(value)
            if mapped == "duration" and isinstance(parsed, (int, float)):
                scale = {"ns": 0.001, "us": 1.0, "usecond": 1.0, "ms": 1000.0, "msecond": 1000.0}.get(unit.lower(), 1.0)
                entry["duration_us"] = round(parsed * scale, 3)
            elif mapped in ("static_smem", "dynamic_smem") and unit:
                entry[mapped] = f"{parsed} {unit}"
            else:
                entry[mapped] = parsed
    return {"kernels": list(kernels.values())}


def _summarize_sass(text: str) -> dict:
    """Extract a compact instruction and spill summary from raw SASS disassembly."""
    opcodes: Counter[str] = Counter()
    kernels: list[str] = []
    local_loads = 0
    local_stores = 0
    lines = text.splitlines()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("Function :", "//--------------------- .text.")):
            kernels.append(stripped)
            continue
        match = _SASS_INST_RE.search(line)
        if not match:
            continue
        full_op = match.group(1)
        base_op = full_op.split(".", 1)[0]
        opcodes[base_op] += 1
        if base_op == "LDL":
            local_loads += 1
        elif base_op == "STL":
            local_stores += 1
    return {
        "sass_lines": len(lines),
        "sass_bytes": len(text.encode("utf-8")),
        "total_instructions": sum(opcodes.values()),
        "local_loads": local_loads,
        "local_stores": local_stores,
        "top_opcodes": [{"opcode": op, "count": cnt} for op, cnt in opcodes.most_common(15)],
        "kernels": kernels[:8],
    }


def _run_ncu(command: list[str], env: dict[str, str]) -> tuple[subprocess.CompletedProcess, str]:
    """Run Nsight Compute with locked base clocks first, falling back to unlocked clocks."""
    report = Path("aka-case.ncu-rep")
    for clock_control in ("base", "none"):
        report.unlink(missing_ok=True)
        ncu_cmd = [
            "ncu", "--target-processes", "all", "--nvtx", "--nvtx-include", "aka_case/",
            "--clock-control", clock_control, "--set", "basic", "--export", "aka-case", *command,
        ]
        run = subprocess.run(ncu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        if run.returncode == 0 and report.is_file():
            return run, clock_control
        if clock_control == "base":
            combined = (run.stdout or "") + "\n" + (run.stderr or "")
            if any(token in combined.lower() for token in ("clock", "err_nvgpuctrperm", "permission", "lock")):
                continue
        return run, clock_control
    return run, "none"


def main():
    mode = os.environ["AKA_CASE_MODE"]
    command = sys.argv[1:]
    env = dict(os.environ)
    env.setdefault("AKA_CASE_WARMUP", "10")
    clock_control = None
    if mode != "measure":
        if not shutil.which("ncu"):
            raise SystemExit("Nsight Compute (ncu) is unavailable on this target")
        run, clock_control = _run_ncu(command, env)
    else:
        run = subprocess.run(command, stdout=subprocess.PIPE, text=True, env=env)
    if run.returncode:
        sys.stderr.write(run.stdout or "")
        if getattr(run, "stderr", None):
            sys.stderr.write(run.stderr)
        return run.returncode

    key = os.environ["AKA_CASE_ID"]
    lines = [line.removeprefix("AKA_TASK_RESULT=") for line in (run.stdout or "").splitlines()
             if line.startswith("AKA_TASK_RESULT=")]
    if mode == "measure":
        if len(lines) != 1:
            sys.stderr.write(run.stdout or "")
            raise SystemExit("Single-case harness must emit one AKA_TASK_RESULT")
        record = json.loads(lines[0])
        if record.get("complete") is not True or record.get("verdict") != "pass":
            raise SystemExit("Single-case validation failed: " + str(record.get("reason", record)))
        latency = [x for x in record["metrics"] if x["name"] == "latency"]
        if (len(latency) != 1 or latency[0].get("context") != key or latency[0].get("unit") != "us"
                or type(latency[0].get("value")) not in (int, float)
                or not math.isfinite(latency[0]["value"]) or latency[0]["value"] <= 0):
            raise SystemExit("Harness must report exactly the selected case in microseconds: " + key)
        print("AKA_CASE_RESULT=" + json.dumps({"case": key, "latency_us": latency[0]["value"], "details": record.get("details", {})}))
        return 0

    # Profile and SASS modes do not require full benchmark latency timing:
    # if the harness emits an AKA_TASK_RESULT, verify correctness passed.
    if lines:
        if len(lines) != 1:
            sys.stderr.write(run.stdout or "")
            raise SystemExit("Single-case harness emitted multiple AKA_TASK_RESULT lines")
        record = json.loads(lines[0])
        if record.get("verdict") != "pass":
            raise SystemExit("Single-case validation failed: " + str(record.get("reason", record)))

    report = Path("aka-case.ncu-rep")
    if not report.is_file():
        sys.stderr.write(run.stdout or "")
        if getattr(run, "stderr", None):
            sys.stderr.write(run.stderr)
        raise SystemExit("No Nsight report for the selected aka_case range")

    if mode == "profile":
        details = subprocess.run(["ncu", "--import", str(report), "--page", "details"],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if details.returncode:
            sys.stderr.write(details.stderr or details.stdout or "")
            return details.returncode
        Path("aka-case.profile.txt").write_text(details.stdout, encoding="utf-8")
        csv_run = subprocess.run(["ncu", "--import", str(report), "--csv", "--page", "details"],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        summary = _summarize_profile_csv(csv_run.stdout) if csv_run.returncode == 0 else {"kernels": []}
        summary["clock_control"] = clock_control
        summary["warmup"] = int(env["AKA_CASE_WARMUP"])
        print(SUMMARY_PREFIX + json.dumps(summary, separators=(",", ":")))
        return 0

    sass_run = subprocess.run(["ncu", "--import", str(report), "--page", "source", "--print-source", "sass"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if sass_run.returncode:
        sys.stderr.write(sass_run.stderr or sass_run.stdout or "")
        return sass_run.returncode
    if not sass_run.stdout:
        raise SystemExit("Nsight returned empty SASS")
    Path("aka-case.sass.txt").write_text(sass_run.stdout, encoding="utf-8")
    summary = _summarize_sass(sass_run.stdout)
    summary["clock_control"] = clock_control
    summary["warmup"] = int(env["AKA_CASE_WARMUP"])
    print(SUMMARY_PREFIX + json.dumps(summary, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())

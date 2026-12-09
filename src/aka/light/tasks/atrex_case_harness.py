"""Built-in single-case harness for Atrex-Bench contracts without case.json."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _clone_value(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone_value(v) for v in value)
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    return value


def _move_to_device(value, device):
    import torch

    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [_move_to_device(v, device) for v in value]
    return value


def _call_model(model, inputs):
    fn = model if callable(model) else model.forward
    if isinstance(inputs, dict):
        return fn(**inputs)
    if isinstance(inputs, (tuple, list)):
        return fn(*inputs)
    return fn(inputs)


def _flatten_tensors(value, prefix="out"):
    import torch

    if torch.is_tensor(value):
        return [(prefix, value)]
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            items.extend(_flatten_tensors(v, f"{prefix}.{k}"))
        return items
    if isinstance(value, (tuple, list)):
        items = []
        for idx, v in enumerate(value):
            items.extend(_flatten_tensors(v, f"{prefix}[{idx}]"))
        return items
    return []


def _default_tolerances(dtype):
    import torch

    if dtype in (torch.float64,):
        return 1e-6, 1e-6
    if dtype in (torch.float32,):
        return 1e-4, 1e-4
    return 1e-2, 1e-2


def _read_tolerances(contract_dir: Path):
    meta_path = contract_dir / "metadata.json"
    if not meta_path.is_file():
        return None, None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except ValueError:
        return None, None
    bc = meta.get("benchmark_contract") if isinstance(meta, dict) else None
    tols = bc.get("correctness_tolerances") if isinstance(bc, dict) else None
    default = tols.get("default") if isinstance(tols, dict) else None
    if isinstance(default, dict):
        atol = default.get("atol")
        rtol = default.get("rtol")
        return (float(atol) if atol is not None else None, float(rtol) if rtol is not None else None)
    return None, None


def _compare_outputs(ref_out, cand_out, *, atol_override=None, rtol_override=None):
    import torch

    ref_tensors = _flatten_tensors(ref_out)
    cand_tensors = _flatten_tensors(cand_out)
    if len(ref_tensors) != len(cand_tensors):
        return False, f"Output tensor count mismatch: ref={len(ref_tensors)} cand={len(cand_tensors)}", 0.0, 0.0
    max_abs_err = 0.0
    max_rel_err = 0.0
    for (rname, rt), (cname, ct) in zip(ref_tensors, cand_tensors):
        if tuple(rt.shape) != tuple(ct.shape):
            return False, f"Shape mismatch on {rname}: ref={tuple(rt.shape)} cand={tuple(ct.shape)}", max_abs_err, max_rel_err
        if rt.is_floating_point() or ct.is_floating_point():
            rf = rt.detach().float()
            cf = ct.detach().float()
            ref_nan = torch.isnan(rf)
            cand_nan = torch.isnan(cf)
            if not torch.equal(ref_nan, cand_nan):
                return False, f"NaN mismatch on {rname}", float("inf"), float("inf")
            valid = ~ref_nan
            if valid.any():
                rv = rf[valid]
                cv = cf[valid]
                diff = (cv - rv).abs()
                abs_err = float(diff.max().item())
                denom = rv.abs().clamp_min(1e-12)
                rel_err = float((diff / denom).max().item())
                max_abs_err = max(max_abs_err, abs_err)
                max_rel_err = max(max_rel_err, rel_err)
                def_atol, def_rtol = _default_tolerances(rt.dtype)
                atol = def_atol if atol_override is None else atol_override
                rtol = def_rtol if rtol_override is None else rtol_override
                if not torch.allclose(cv, rv, atol=atol, rtol=rtol):
                    return (
                        False,
                        f"Value mismatch on {rname}: max_abs={abs_err:.4g} max_rel={rel_err:.4g} (atol={atol}, rtol={rtol})",
                        max_abs_err,
                        max_rel_err,
                    )
        else:
            if not torch.equal(rt.detach(), ct.detach()):
                return False, f"Exact mismatch on non-float output {rname}", 1.0, 1.0
    return True, "", max_abs_err, max_rel_err


def _time_eager_cuda(fn, *, warmup: int, repeat: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeat + 1)]
    events[0].record()
    for ev in events[1:]:
        fn()
        ev.record()
    events[-1].synchronize()
    samples = [s.elapsed_time(e) * 1000.0 for s, e in zip(events, events[1:])]
    return float(statistics.median(samples))


def _time_cpu(fn, *, warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1_000_000.0)
    return max(1e-3, float(statistics.median(samples)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--entry", default="kernel.py")
    args = parser.parse_args(argv)

    import torch

    contract_dir = Path(args.contract).resolve()
    candidate_dir = Path(args.candidate).resolve()
    case_id = args.case_id
    mode = os.environ.get("AKA_CASE_MODE", "measure")
    warmup = max(1, int(os.environ.get("AKA_CASE_WARMUP", "10")))
    repeat = max(1, int(os.environ.get("AKA_CASE_REPEAT", "50")))

    shapes = json.loads((contract_dir / "shapes.json").read_text(encoding="utf-8"))
    if case_id not in shapes:
        raise SystemExit(f"Unknown case ID {case_id!r} in shapes.json")
    shape_spec = shapes[case_id]
    if isinstance(shape_spec, dict) and ("input_kwargs" in shape_spec or "init_kwargs" in shape_spec):
        init_kwargs = dict(shape_spec.get("init_kwargs") or {})
        input_kwargs = dict(shape_spec.get("input_kwargs") or {})
    elif isinstance(shape_spec, dict):
        init_kwargs = {}
        input_kwargs = dict(shape_spec)
    else:
        raise SystemExit(f"Unsupported shape descriptor for {case_id!r}")

    entry_path = candidate_dir / args.entry
    if not entry_path.is_file() and (candidate_dir / "solution.py").is_file():
        entry_path = candidate_dir / "solution.py"
    if not entry_path.is_file():
        raise SystemExit(f"Missing candidate entry file: {entry_path}")

    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))
    if str(contract_dir) not in sys.path:
        sys.path.insert(1, str(contract_dir))

    input_mod = _load_module("aka_atrex_input", contract_dir / "input.py")
    ref_mod = _load_module("aka_atrex_reference", contract_dir / "reference.py")
    cand_mod = _load_module("aka_atrex_candidate", entry_path)

    factory = (getattr(input_mod, "_make_inputs", None)
               or getattr(input_mod, "make_inputs", None)
               or getattr(input_mod, "get_inputs", None))
    if not callable(factory):
        raise SystemExit("contract/input.py must define _make_inputs, make_inputs, or get_inputs")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda") if use_cuda else torch.device("cpu")
    torch.manual_seed(0)
    if use_cuda:
        torch.cuda.manual_seed_all(0)

    raw_inputs = factory(**input_kwargs)
    if use_cuda:
        raw_inputs = _move_to_device(raw_inputs, device)

    ref_model = ref_mod.Model(**init_kwargs)
    cand_model = cand_mod.Model(**init_kwargs)
    if isinstance(ref_model, torch.nn.Module):
        ref_model = ref_model.to(device).eval()
    if isinstance(cand_model, torch.nn.Module):
        cand_model = cand_model.to(device).eval()

    atol, rtol = _read_tolerances(contract_dir)
    with torch.no_grad():
        ref_out = _call_model(ref_model, _clone_value(raw_inputs))
        cand_out = _call_model(cand_model, _clone_value(raw_inputs))
        if use_cuda:
            torch.cuda.synchronize()
        ok, reason, max_abs, max_rel = _compare_outputs(ref_out, cand_out, atol_override=atol, rtol_override=rtol)
        if not ok:
            print("AKA_TASK_RESULT=" + json.dumps({
                "verdict": "fail",
                "complete": False,
                "reason": reason,
                "metrics": [],
                "details": {"max_abs_err": max_abs, "max_rel_err": max_rel},
            }, separators=(",", ":")))
            return 0

        bench_inputs = _clone_value(raw_inputs)

        def invoke_cand():
            return _call_model(cand_model, bench_inputs)

        if mode in ("profile", "sass"):
            if use_cuda:
                from aka.bench import profile
                profile(invoke_cand, (), warmup=warmup)
            else:
                for _ in range(warmup):
                    invoke_cand()
            print("AKA_TASK_RESULT=" + json.dumps({
                "verdict": "pass",
                "complete": True,
                "metrics": [],
                "details": {"max_abs_err": max_abs, "max_rel_err": max_rel},
            }, separators=(",", ":")))
            return 0

        timing_mode = "cpu"
        if use_cuda:
            try:
                from aka.bench import measure
                median_us = float(measure(invoke_cand, (), warmup=warmup, repeat=repeat).median_us)
                timing_mode = "cuda_graph"
            except Exception:
                median_us = _time_eager_cuda(invoke_cand, warmup=warmup, repeat=repeat)
                timing_mode = "cuda_event"
        else:
            median_us = _time_cpu(invoke_cand, warmup=warmup, repeat=min(repeat, 20))

        if not math.isfinite(median_us) or median_us <= 0:
            raise SystemExit(f"Invalid measured latency: {median_us}")

        print("AKA_TASK_RESULT=" + json.dumps({
            "verdict": "pass",
            "complete": True,
            "metrics": [{"name": "latency", "value": round(median_us, 4), "unit": "us", "context": case_id}],
            "details": {"max_abs_err": max_abs, "max_rel_err": max_rel, "timing": timing_mode},
        }, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

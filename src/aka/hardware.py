"""Target hardware probe and baseline prompt formatter. Zero third-party dependencies."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys

HARDWARE_PREFIX = "AKA_HARDWARE_INFO="
_GPU_TOOLS = ("nvcc", "ncu", "nvdisasm", "cuobjdump", "hipcc", "rocprof")

# CUDA Driver API CUdevice_attribute constants (cuda.h).
_CU_ATTR = {
    "max_shared_memory_per_block_bytes": 8,
    "warp_size": 10,
    "clock_rate_khz": 13,
    "sm_count": 16,
    "memory_clock_rate_khz": 36,
    "memory_bus_width_bits": 37,
    "l2_cache_bytes": 38,
    "compute_major": 75,
    "compute_minor": 76,
    "max_shared_memory_per_sm_bytes": 81,
    "max_shared_memory_per_block_optin_bytes": 97,
}


def _probe_cuda_driver() -> dict:
    info: dict = {}
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return info
        count = ctypes.c_int()
        if lib.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value <= 0:
            return info
        info["gpu_count"] = count.value
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return info
        name_buf = ctypes.create_string_buffer(256)
        if lib.cuDeviceGetName(name_buf, len(name_buf), dev) == 0:
            info["device_name"] = name_buf.value.decode("utf-8", errors="replace").strip()
        total_mem = ctypes.c_size_t()
        for sym in ("cuDeviceTotalMem_v2", "cuDeviceTotalMem"):
            fn = getattr(lib, sym, None)
            if fn is not None and fn(ctypes.byref(total_mem), dev) == 0:
                info["total_memory_gib"] = round(total_mem.value / (1024**3), 1)
                break
        attrs = {}
        for key, code in _CU_ATTR.items():
            val = ctypes.c_int()
            if lib.cuDeviceGetAttribute(ctypes.byref(val), code, dev) == 0 and val.value > 0:
                attrs[key] = val.value
        if "compute_major" in attrs and "compute_minor" in attrs:
            info["arch"] = f"sm_{attrs['compute_major']}{attrs['compute_minor']}"
        if "sm_count" in attrs:
            info["sm_count"] = attrs["sm_count"]
        if "warp_size" in attrs:
            info["warp_size"] = attrs["warp_size"]
        if "l2_cache_bytes" in attrs:
            info["l2_cache_mib"] = round(attrs["l2_cache_bytes"] / (1024**2), 1)
        smem_block = attrs.get("max_shared_memory_per_block_optin_bytes") or attrs.get("max_shared_memory_per_block_bytes")
        if smem_block:
            info["shared_memory_per_block_kib"] = round(smem_block / 1024, 1)
        if "max_shared_memory_per_sm_bytes" in attrs:
            info["shared_memory_per_sm_kib"] = round(attrs["max_shared_memory_per_sm_bytes"] / 1024, 1)
        if "clock_rate_khz" in attrs:
            info["max_sm_clock_mhz"] = round(attrs["clock_rate_khz"] / 1000)
        if "memory_clock_rate_khz" in attrs and "memory_bus_width_bits" in attrs:
            # DDR/HBM transfers 2 data beats per memory clock cycle.
            bw = 2.0 * attrs["memory_clock_rate_khz"] * 1e3 * (attrs["memory_bus_width_bits"] / 8.0) / 1e9
            info["memory_bandwidth_gb_s"] = round(bw, 1)
    except OSError:
        return info
    except Exception:
        return info
    return info


def _probe_torch() -> dict:
    info: dict = {}
    try:
        import torch
    except Exception:
        return info
    info["torch_version"] = str(getattr(torch, "__version__", ""))
    if getattr(torch.version, "cuda", None):
        info["cuda_version"] = str(torch.version.cuda)
    if getattr(torch.version, "hip", None):
        info["rocm_version"] = str(torch.version.hip)
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            props = torch.cuda.get_device_properties(0)
            info["gpu_count"] = torch.cuda.device_count()
            info["device_name"] = str(props.name).strip()
            gcn = getattr(props, "gcnArchName", "")
            if gcn:
                info["arch"] = str(gcn).split(":")[0]
            elif hasattr(props, "major") and hasattr(props, "minor"):
                info["arch"] = f"sm_{props.major}{props.minor}"
            if getattr(props, "multi_processor_count", 0):
                info["sm_count"] = int(props.multi_processor_count)
            if getattr(props, "total_memory", 0):
                info["total_memory_gib"] = round(props.total_memory / (1024**3), 1)
            if getattr(props, "warp_size", 0):
                info["warp_size"] = int(props.warp_size)
            l2 = getattr(props, "L2_cache_size", 0)
            if l2:
                info["l2_cache_mib"] = round(l2 / (1024**2), 1)
            smem_block = getattr(props, "shared_memory_per_block_optin", 0) or getattr(props, "shared_memory_per_block", 0)
            if smem_block:
                info["shared_memory_per_block_kib"] = round(smem_block / 1024, 1)
            smem_sm = getattr(props, "shared_memory_per_multiprocessor", 0)
            if smem_sm:
                info["shared_memory_per_sm_kib"] = round(smem_sm / 1024, 1)
    except Exception:
        pass
    return {k: v for k, v in info.items() if v not in ("", None)}


def _probe_nvidia_smi() -> dict:
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return {}
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if not lines:
        return {}
    parts = [p.strip() for p in lines[0].split(",")]
    info: dict = {"gpu_count": len(lines)}
    if len(parts) >= 1 and parts[0]:
        info["device_name"] = parts[0]
    if len(parts) >= 2 and parts[1]:
        info["driver_version"] = parts[1]
    if len(parts) >= 3:
        try:
            info["total_memory_gib"] = round(float(parts[2]) / 1024.0, 1)
        except ValueError:
            pass
    if len(parts) >= 4:
        try:
            info["max_sm_clock_mhz"] = round(float(parts[3]))
        except ValueError:
            pass
    return info


def probe_hardware() -> dict:
    """Collect lightweight GPU and host specifications on the execution target."""
    info: dict = {}
    for layer in (_probe_nvidia_smi(), _probe_torch(), _probe_cuda_driver()):
        for key, value in layer.items():
            if value not in (None, "") and key not in info:
                info[key] = value
    # Prefer CUDA driver attributes for exact smem/L2/bandwidth and torch for runtime versions.
    driver_info = _probe_cuda_driver()
    for key in ("l2_cache_mib", "shared_memory_per_block_kib", "shared_memory_per_sm_kib",
                "memory_bandwidth_gb_s", "sm_count", "warp_size", "arch"):
        if key in driver_info:
            info[key] = driver_info[key]
    tools = [tool for tool in _GPU_TOOLS if shutil.which(tool)]
    if tools:
        info["tools"] = tools
    cpu_count = os.cpu_count()
    if cpu_count:
        info["cpu_count"] = cpu_count
    arch = platform.machine()
    if arch:
        info["host_arch"] = arch
    return info


def extract_hardware_info(stdout: str) -> dict | None:
    """Parse the last AKA_HARDWARE_INFO line from a baseline receipt stdout."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(HARDWARE_PREFIX):
            try:
                value = json.loads(line[len(HARDWARE_PREFIX):])
            except ValueError:
                return None
            if isinstance(value, dict) and value:
                return value
    return None


def hardware_info_from_environment(env: dict | None) -> dict | None:
    """Normalize gateway/Atrex-Bench runtime environment dicts into format_hardware() fields."""
    if not isinstance(env, dict) or not env:
        return None
    info: dict = {}
    gpu_name = env.get("device_name") or env.get("gpu_name")
    if isinstance(gpu_name, str) and gpu_name.strip():
        info["device_name"] = gpu_name.strip()
    arch = env.get("arch") or env.get("gpu_arch")
    if isinstance(arch, str) and arch.strip():
        info["arch"] = arch.strip()
    for dst, srcs in (
        ("sm_count", ("sm_count", "multi_processor_count")),
        ("warp_size", ("warp_size",)),
        ("gpu_count", ("gpu_count",)),
        ("max_sm_clock_mhz", ("max_sm_clock_mhz", "clock_sm_max_mhz")),
    ):
        for src in srcs:
            val = env.get(src)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                info[dst] = round(val)
                break
    for dst in ("total_memory_gib", "l2_cache_mib", "shared_memory_per_block_kib",
                "shared_memory_per_sm_kib", "memory_bandwidth_gb_s"):
        val = env.get(dst)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            info[dst] = round(float(val), 1)
    if "total_memory_gib" not in info:
        mem_mb = env.get("memory_total_mb")
        if isinstance(mem_mb, (int, float)) and not isinstance(mem_mb, bool) and mem_mb > 0:
            info["total_memory_gib"] = round(float(mem_mb) / 1024.0, 1)
    for dst in ("driver_version", "torch_version", "triton_version"):
        val = env.get(dst)
        if isinstance(val, str) and val.strip():
            info[dst] = val.strip()
    backend = str(env.get("accelerator_backend") or "").lower()
    cuda_ver = env.get("cuda_version") or (env.get("runtime_version") if backend != "rocm" else None)
    rocm_ver = env.get("rocm_version") or (env.get("runtime_version") if backend == "rocm" else None)
    if isinstance(cuda_ver, str) and cuda_ver.strip():
        info["cuda_version"] = cuda_ver.strip()
    if isinstance(rocm_ver, str) and rocm_ver.strip():
        info["rocm_version"] = rocm_ver.strip()
    return info or None


def format_hardware(info: dict | None, target: dict | None = None) -> str:
    """Render target hardware specifications as concise plain language for the initial prompt."""
    data = dict(info or {})
    target = dict(target or {})
    lines: list[str] = []

    gpu_name = data.get("device_name") or target.get("gpu")
    if gpu_name:
        specs = []
        if data.get("arch"):
            specs.append(str(data["arch"]))
        if data.get("sm_count"):
            specs.append(f"{data['sm_count']} SMs")
        if data.get("warp_size"):
            specs.append(f"warp size {data['warp_size']}")
        gpu_count = target.get("num_gpus") or data.get("gpu_count")
        if gpu_count and int(gpu_count) > 1:
            specs.append(f"{gpu_count} GPUs")
        suffix = f" ({', '.join(specs)})" if specs else ""
        lines.append(f"- GPU: {gpu_name}{suffix}")

    mem_parts = []
    if data.get("total_memory_gib"):
        mem_parts.append(f"{data['total_memory_gib']} GiB")
    if data.get("l2_cache_mib"):
        mem_parts.append(f"{data['l2_cache_mib']} MiB L2 cache")
    if data.get("shared_memory_per_block_kib") and data.get("shared_memory_per_sm_kib"):
        mem_parts.append(
            f"{data['shared_memory_per_block_kib']} KiB max shared memory/block "
            f"({data['shared_memory_per_sm_kib']} KiB/SM)"
        )
    elif data.get("shared_memory_per_block_kib"):
        mem_parts.append(f"{data['shared_memory_per_block_kib']} KiB max shared memory/block")
    elif data.get("shared_memory_per_sm_kib"):
        mem_parts.append(f"{data['shared_memory_per_sm_kib']} KiB shared memory/SM")
    if data.get("memory_bandwidth_gb_s"):
        mem_parts.append(f"~{data['memory_bandwidth_gb_s']} GB/s peak bandwidth")
    if mem_parts:
        lines.append("- Memory: " + ", ".join(mem_parts))

    runtime_parts = []
    if data.get("max_sm_clock_mhz"):
        runtime_parts.append(f"max SM {data['max_sm_clock_mhz']} MHz")
    if data.get("driver_version"):
        runtime_parts.append(f"driver {data['driver_version']}")
    if data.get("cuda_version"):
        runtime_parts.append(f"CUDA {data['cuda_version']}")
    if data.get("rocm_version"):
        runtime_parts.append(f"ROCm {data['rocm_version']}")
    if data.get("torch_version"):
        runtime_parts.append(f"PyTorch {data['torch_version']}")
    if data.get("triton_version"):
        runtime_parts.append(f"Triton {data['triton_version']}")
    if runtime_parts:
        lines.append("- Runtime: " + ", ".join(runtime_parts))

    if data.get("tools"):
        lines.append("- Target tools: " + ", ".join(data["tools"]))

    if not lines and (data.get("host_arch") or data.get("cpu_count")):
        host_parts = []
        if data.get("host_arch"):
            host_parts.append(str(data["host_arch"]))
        if data.get("cpu_count"):
            host_parts.append(f"{data['cpu_count']} CPUs")
        lines.append("- Host: " + ", ".join(host_parts))

    if not lines:
        return ""
    return "Target hardware\n" + "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    command = list(sys.argv[1:] if argv is None else argv)
    if not command:
        info = probe_hardware()
        if info:
            print(HARDWARE_PREFIX + json.dumps(info, sort_keys=True, separators=(",", ":")), flush=True)
        return 0
    completed = subprocess.run(command)
    info = probe_hardware()
    if info:
        print(HARDWARE_PREFIX + json.dumps(info, sort_keys=True, separators=(",", ":")), flush=True)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())

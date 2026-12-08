"""GPU graph timing for task scripts. Only the GPU process needs PyTorch."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import statistics


@dataclass(frozen=True)
class MeasureResult:
    samples_us: tuple[float, ...]

    @property
    def median_us(self) -> float:
        return statistics.median(self.samples_us)

    @property
    def mean_us(self) -> float:
        return statistics.fmean(self.samples_us)


def _check_graph(graph) -> None:
    import torch

    # Empty replays can have perfectly plausible event times for small kernels.
    if torch.version.hip:
        get_nodes = ctypes.CDLL("libamdhip64.so").hipGraphGetNodes
    else:
        get_nodes = ctypes.CDLL("libcuda.so.1").cuGraphGetNodes
    count = ctypes.c_size_t()
    status = get_nodes(ctypes.c_void_p(graph.raw_cuda_graph()), None, ctypes.byref(count))
    if status:
        raise RuntimeError(f"{get_nodes.__name__} failed with error {status}")
    if not count.value:
        raise RuntimeError(
            "Empty CUDA graph. Get the current CUDA stream inside fn on every launch."
        )


def measure(fn, args, *, warmup=10, repeat=100, calls_per_graph=1) -> MeasureResult:
    """Time fn(*args) on the GPU and return one per-call sample per replay.

    Warm up eagerly, capture calls_per_graph calls with the same arguments,
    then warm up the graph twice. Inputs must be safe to reuse across calls.
    """
    for name, value, minimum in (("warmup", warmup, 0), ("repeat", repeat, 1),
                                 ("calls_per_graph", calls_per_graph, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    import torch

    args = tuple(args)
    device = next((x.device for x in args if torch.is_tensor(x) and x.is_cuda), None)
    with torch.cuda.device(device):
        for _ in range(warmup):
            fn(*args)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            for _ in range(calls_per_graph):
                fn(*args)
        _check_graph(graph)
        graph.instantiate()

        # Initialize events before timing so lazy creation cannot stall a replay.
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeat + 1)]
        for event in events:
            event.record()
        graph.replay()
        graph.replay()
        events[0].record()
        for event in events[1:]:
            graph.replay()
            event.record()
        events[-1].synchronize()
        return MeasureResult(tuple(
            start.elapsed_time(end) * 1000 / calls_per_graph
            for start, end in zip(events, events[1:])
        ))


def profile(fn, args, *, warmup=None, range_name="aka_case"):
    """Warm up fn(*args) on the GPU, then run one NVTX-delimited capture call."""
    if warmup is None:
        warmup = int(os.environ.get("AKA_CASE_WARMUP", "10"))
    if type(warmup) is not int or warmup < 1:
        raise ValueError("warmup must be an integer >= 1")

    import torch

    args = tuple(args)
    device = next((x.device for x in args if torch.is_tensor(x) and x.is_cuda), None)
    with torch.cuda.device(device):
        for _ in range(warmup):
            fn(*args)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(range_name)
        try:
            result = fn(*args)
        finally:
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        return result

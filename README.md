# Atrex Kernel Agent

AKA runs asynchronous kernel optimization tasks. An application supplies a source tree, a frozen correctness and timing contract, an execution target, and an objective. The research agent can profile and modify candidate kernels. The parent can reconnect to the task and export an accepted source revision.

## Example Prompt

Paste this prompt to your coding agent to start an optimization run:

> Use Atrex Kernel Agent (`aka`, `aka-for-rsi` branch) to launch kernel optimization for all operators under `<path/to/operators>`, using the strongest verified implementation as both `baseline` and `seed`, and evaluate locally (`backend: "local"`, or switch to `agate` / a Kubernetes Pod `remote` if needed). Give each operator a budget of `20` episodes with high `evaluations` and `executions` limits (e.g. `1000000`) so runs are not stopped early by eval/exec caps, and set up an hourly monitor to automatically restart any interrupted workers (`aka task start`). Before launching, verify the environment and ask me for any missing inputs (such as contract/workload paths, execution backend/target, `agent` runtime/model, entry filename, or extra optimization constraints).

## Install

Install the SDK with Python 3.10 or later:

```sh
python -m pip install .
aka --help
aka task --help
```

If you target the Agate GPU gateway, also install the compatible `atrex-gateway-client` SDK and configure `~/.atrex/config.json`.

## Quick Start

### Minimum required inputs

A `baseline`/`seed` source tree plus a `workload` is **not sufficient by itself**: AKA must also freeze a **`contract`** that defines how to verify correctness and measure latency, along with an **`execution` / `target`** (where to run) and an **`objective`** (which metric to optimize):

| Input | Required | Notes |
| --- | :---: | --- |
| `contract` | Yes | Frozen correctness oracle + timing harness directory (`contract.json` + `judge.py` for custom commands, or `reference.py` + `input.py` + `shapes.json` for `atrex-bench`). |
| `baseline` / `seed` | At least one | Initial source **directories** (paths in `task.json` resolve relative to `task.json`). In `aka.submit()`, `seed` defaults to `baseline`; in a normalized `task.json` (with `"adapter"`), `baseline` defaults to `seed`. |
| `workload` | Optional | Shapes/cases JSON frozen into `contract/workload.json` (or `contract/shapes.json` for `atrex-bench.v1`). Omit if already inside `contract/`. |
| `execution` / `target` | Yes | `{"backend": "local"}` (local machine/GPU), `{"backend": "agate", "gpu": "H100"}`, or `{"backend": "remote", "config": {"pod": ..., "namespace": ..., "uid": ..., "transport": "kubectl"\|"asicli", ...}}` for a Kubernetes/ASI Pod. |
| `objective` | Yes | Metric direction/constraints, e.g. minimize `latency_geomean` or `latency` in `us`. |
| `agent` | To run an agent | Supports `runtime` (`claude`, `codex`, `antigravity` — resolves `antigravity` or `agy` — or `pi`), plus optional `model`, `reasoning_effort`, `provider`, and `profile` (`~/.atrex/aka-agents.json`). Direct `aka.submit()` / direct-package JSON defaults to `{"runtime": "claude"}` (`agent={}` disables autonomous authoring); normalized `task.json` (with `"adapter"`) omits the agent unless `"agent"` is explicitly set. |
| `budget` | Optional | Positive ints for `episodes`, `evaluations`, `executions`, `tokens`. **Defaults to `episodes=1, evaluations=100, executions=100`**; hitting any cap stops the task (`budget_exhausted`), so set high `evaluations`/`executions` if you only want to cap by `episodes`. |
| `notes` | Optional | Extra optimization guidance or constraints (e.g. file-size limits, prioritized shapes) passed to every research episode. |

Once a reusable `contract` package exists (or you point at an existing Atrex-Bench operator directory), starting a new run only needs swapping `baseline`/`seed` and `workload`.

**Preflight before submitting:** verify `aka` is installed, the chosen `agent.runtime` CLI (`claude`, `codex`, `agy`/`antigravity`, or `pi`) is on `PATH` and signed in, and (for Agate) `atrex-gateway-client` + `~/.atrex/config.json` are configured. Note that `--key` is idempotent: modifying task inputs requires a new key.

### Option A: Custom command contract (local, Pod, or Agate)

Minimal directory layout:

```text
my-task/
├── baseline/
│   └── kernel.py          # Initial implementation (seed defaults to baseline)
├── workload.json          # Optional workload shapes/parameters
└── contract/
    ├── contract.json      # Command argv, instructions, and delivery contract
    └── judge.py           # Verifies accuracy, times with aka.bench.measure, prints AKA_TASK_RESULT=...
```

`contract/contract.json`:

```json
{
  "adapter": "command",
  "config": {
    "command": ["python3", "{contract}/judge.py", "{candidate}", "{contract}/workload.json"],
    "instructions": "Optimize forward() in kernel.py while preserving numerical correctness.",
    "delivery": {"entry": "kernel.py"}
  }
}
```

`contract/judge.py` prints one final JSON line prefixed with `AKA_TASK_RESULT=` (using `aka.bench.measure` for CUDA/ROCm Graph timing on GPUs):

```python
import json
# ... validate correctness and compute median latency in microseconds ...
print("AKA_TASK_RESULT=" + json.dumps({
    "verdict": "pass",
    "complete": True,
    "metrics": [{"name": "latency", "value": median_us, "unit": "us"}],
}))
```

Submit and monitor from Python:

```python
import aka

job = aka.submit(
    contract="my-task/contract",
    baseline="my-task/baseline",
    workload="my-task/workload.json",
    execution={"backend": "local"},  # or {"backend": "agate", "gpu": "H100"} / {"backend": "remote", ...}
    objective={"ordering": "lexicographic", "metrics": [{"name": "latency", "unit": "us", "direction": "minimize"}]},
    agent={"runtime": "claude", "reasoning_effort": "high"},  # or codex / antigravity / pi
    budget={"episodes": 5, "evaluations": 40, "executions": 80},
    key="my-kernel-v1",
)
print(job.id, job.status())
```

### Option B: Atrex-Bench operator contract (Agate)

If your operator already follows the Atrex-Bench layout (`reference.py`, `input.py`, `shapes.json`, plus optional `metadata.json` / `roofline.json`), no `judge.py` is needed. See [examples/task-contracts/native-vector/task.json](examples/task-contracts/native-vector/task.json) for a runnable template, and add an `"agent"` block to launch autonomous optimization:

```json
{
  "schema_version": 1,
  "adapter": "atrex-bench",
  "contract": "contract",
  "baseline": "source",
  "seed": "source",
  "target": {"backend": "agate", "gpu": "H100", "profile": "prod", "timeout_s": 600},
  "config": {"name": "vector-double", "entry": "kernel.py", "runner_overrides": {"warmup_iters": 5}},
  "objective": {"ordering": "lexicographic", "metrics": [{"name": "latency_geomean", "unit": "us", "direction": "minimize"}]},
  "agent": {"runtime": "claude", "reasoning_effort": "high"},
  "budget": {"episodes": 5, "evaluations": 40, "executions": 80}
}
```

Common `atrex-bench` `config` options:
- `entry` defaults to `kernel.py` (exporting `Model`) — set `"entry": "solution.py"` if your source file is `solution.py`.
- `lock_clocks` defaults to `true` — set `"lock_clocks": false` on GPUs that do not support clock locking.
- For slow builds or long benchmarks, increase `target.timeout_s`, `config.options.timeout_s`, and `config.runner_overrides` (`candidate_timeout_s`, `compile_timeout_s`, `perf_timeout_s`).

### Manage tasks via CLI

```sh
# Submit and start a detached background worker (default ledger root: ~/.atrex/aka-tasks)
aka task submit task.json --key my-kernel-v1

# Check progress, inspect accepted candidates, and export the best source
aka task status <TASK_ID>
aka task results <TASK_ID> --summary
aka task export <TASK_ID> <CANDIDATE_ID> ./exported-best

# Recover an interrupted worker, or continue with a higher budget
aka task start <TASK_ID>
aka task control <TASK_ID> resume --budget new-budget.json
```

## Agent Commands & Documentation

Inside a bound Agent session, use `aka results`, `aka events`, `aka case`,
`aka execution`, `aka measure`, `aka cancel` and `aka submit-candidate`. Parent workflows
manage tasks with `aka task`.

Use `aka.submit(..., execution={"backend": "local"})` for local experiments. For an existing Pod, select `remote` and supply its placement and transport settings. Research commands use the same target as evaluation. Use `aka.job(task_id)` to reconnect, `job.results()` to select a candidate and `job.export(candidate_id, destination)` to retrieve its source.

The [task interface](docs/task-execution.md) describes the contract, CLI, agent configuration and remote execution. [Native vector example](examples/task-contracts/native-vector/task.json).

## Build & Test

To build the source distribution and wheel, run `python -m build`. Run the regression suite with `python -m unittest discover -s tests` after installing the SDK.

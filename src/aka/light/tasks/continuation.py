"""Describe the optimization goal and summarize measured acceptance latencies."""
from collections import Counter
import json
from statistics import geometric_mean

from .case_cli import case_recipe
from .objective import MetricObjective
from .service import assessment


MICROSECONDS_PER_UNIT = {"ns": 0.001, "us": 1, "µs": 1, "μs": 1, "ms": 1000, "s": 1_000_000}


def shape_column(contract, contexts, *, shared_header=True):
    """Join opaque metric contexts to the frozen harness's declared cases for display."""
    def read_file(name):
        return (contract / name).read_bytes()

    try:
        shapes = json.loads(read_file("shapes.json"))
        specs = shapes if isinstance(shapes, dict) else {}
    except (OSError, ValueError):
        specs = {}
    if (contract / "case.json").is_file():
        try:
            _, cases, legacy = case_recipe(read_file)
        except (OSError, ValueError):
            pass  # Diagnostics are optional for full-suite acceptance.
        else:
            specs = cases | specs if legacy else specs | cases
    fields = {}
    for key in contexts:
        spec = specs.get(key)
        if not isinstance(spec, dict):
            if spec is not None:
                fields[key] = {("case", "workload"): spec}
            continue
        init = spec.get("init_kwargs")
        inputs = spec.get("input_kwargs")
        if (spec.keys() <= {"input_kwargs", "init_kwargs"} and
                (init is None or isinstance(init, dict)) and isinstance(inputs, dict)):
            # Keep constructor and input arguments distinct even if both use the same name.
            fields[key] = {("init", k): v for k, v in (init or {}).items()}
            fields[key].update({("input", k): v for k, v in inputs.items()})
        else:
            fields[key] = {("case", k): v for k, v in spec.items()}

    axes = next(iter(fields.values()), {})
    shared = shared_header and bool(axes) and len(fields) == len(contexts) and all(
        args.keys() == axes.keys() for args in fields.values()
    )

    def axis_name(axis):
        scope, name = axis
        return f"init.{name}" if scope == "init" else name

    heading = "(" + ", ".join(map(axis_name, axes)) + ")" if shared else "Shape"
    labels = {}
    for key in contexts:
        args = fields.get(key)
        if not args:
            labels[key] = key
            continue
        parts = []
        for axis in (axes if shared else args):
            value = json.dumps(args[axis], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            parts.append(value if shared else f"{axis_name(axis)}={value}")
        labels[key] = "(" + ", ".join(parts) + ")"
    counts = Counter(labels.values())
    for key, label in labels.items():
        if counts[label] > 1:
            labels[key] = f"{label} [{key}]"
    return heading, labels


def objective_prompt(goal, contract):
    """Render the Agent's goal while preserving the SDK's serialized description."""
    if not isinstance(goal, MetricObjective):
        return goal.describe()

    items = [*goal.metrics, *goal.constraints]
    contexts = {item["context"] for item in items if item.get("context")}
    labels = shape_column(contract, contexts, shared_header=False)[1] if contexts else {}

    def metric(item):
        name = item["name"]
        if name in ("geomean", "latency_geomean") and item["unit"] in MICROSECONDS_PER_UNIT:
            name = "the geometric mean latency"
        context = item.get("context")
        if context:
            name += f" for `{context}`"
            if labels[context] != context:
                name += " " + labels[context]
        return name

    lines = []
    if len(goal.metrics) > 1:
        lines.append("Compare metrics in order. Use the next metric to break ties."
                     if goal.ordering == "lexicographic" else
                     "A Pareto improvement must improve at least one metric without worsening any other.")
    for item in goal.metrics:
        unit = "microseconds" if item["unit"] in ("us", "µs", "μs") else item["unit"]
        lines.append(f"{item['direction'].capitalize()} {metric(item)}, measured in {unit}.")
        if item.get("tolerance"):
            lines.append(f"Treat differences up to {item['tolerance']} {unit} as a tie for this metric.")
    for item in goal.constraints:
        bound = "at most" if item["operator"] == "le" else "at least"
        lines.append(f"Keep {metric(item)} {bound} {item['limit']} {item['unit']}.")
    return "\n".join(lines)


def latencies(record):
    return {m.context: m.value * MICROSECONDS_PER_UNIT[m.unit] for m in record.metrics
            if m.name == "latency" and m.context and m.unit in MICROSECONDS_PER_UNIT and m.value > 0}


def aggregate(record, values):
    for m in record.metrics:
        if m.name in ("geomean", "latency_geomean") and not m.context and m.unit in MICROSECONDS_PER_UNIT:
            return m.value * MICROSECONDS_PER_UNIT[m.unit]
    return geometric_mean(values.values())


def best_candidate(db, task_id, goal):
    rows = db.execute("""
        SELECT e.id, e.role, e.created, e.assessment,
               EXISTS(SELECT 1 FROM submissions s WHERE s.task_id=e.task_id AND s.evaluation_id=e.id) AS published
        FROM evaluations e
        WHERE e.task_id=? AND e.role='candidate' AND e.scope='acceptance'
          AND e.state='finished' AND json_extract(e.assessment, '$.complete')=1
          AND json_extract(e.assessment, '$.verdict')='pass'
        ORDER BY e.created ASC, e.id ASC
    """, (task_id,)).fetchall()
    eligible = []
    for row in rows:
        record = assessment(json.loads(row["assessment"]))
        values = latencies(record)
        if values and goal.eligible(record):
            eligible.append((row, record, values))
    if not eligible:
        return None
    frontier = [
        item for item in eligible
        if not any(
            other[0]["id"] != item[0]["id"] and goal.compare(other[1], item[1]) == "better"
            for other in eligible
        )
    ]
    return min(
        frontier,
        key=lambda item: (
            aggregate(item[1], item[2]),
            0 if item[0]["published"] else 1,
            item[0]["created"],
            item[0]["id"],
        ),
    )[0]


def latest_baseline(db, task_id):
    return db.execute("""
        SELECT id, role, created, assessment FROM evaluations
        WHERE task_id=? AND role='baseline' AND scope='acceptance'
          AND state='finished' AND json_extract(assessment, '$.complete')=1
          AND json_extract(assessment, '$.verdict')='pass'
        ORDER BY created DESC, id DESC LIMIT 1
    """, (task_id,)).fetchone()


def comparison_prompt(db, task_id, contract, goal, candidate, full_prompt=None):
    current = assessment(json.loads(candidate["assessment"]))
    values = latencies(current)
    if not values:
        return full_prompt or objective_prompt(goal, contract)
    metrics = goal.metrics if isinstance(goal, MetricObjective) else []
    geometric_objective = (len(metrics) == 1 and metrics[0]["name"] in ("geomean", "latency_geomean")
                           and metrics[0]["direction"] == "minimize" and metrics[0]["unit"] in MICROSECONDS_PER_UNIT
                           and not metrics[0].get("context"))
    baseline_only = candidate["role"] == "baseline"
    baseline = current if baseline_only else None
    if not baseline_only:
        row = latest_baseline(db, task_id)
        if row and row["assessment"]:
            parsed = assessment(json.loads(row["assessment"]))
            if parsed.environment == current.environment and latencies(parsed).keys() == values.keys():
                baseline = parsed
    before = latencies(baseline) if baseline is not None else {}
    heading, labels = shape_column(contract, values)
    col_width = max(len(heading), len("Geometric mean"), *(len(label) for label in labels.values())) + 4

    def row(label, old, new):
        left = f"{old:.3f}" if old is not None else "—"
        right = f"{new:.3f}" if new is not None else "—"
        return f"{label:<{col_width}}{left} → {right}"

    instruction = full_prompt or objective_prompt(goal, contract)
    if geometric_objective and not full_prompt and not goal.constraints and not metrics[0].get("tolerance"):
        instruction = f"Continue optimizing the kernel to minimize geometric mean latency across all {len(values)} cases."
    lines = [instruction.rstrip(), "", f"{heading:<{col_width}}Latency in µs (baseline → current best)",
             row("Geometric mean", aggregate(baseline, before) if baseline is not None else None, None if baseline_only else aggregate(current, values))]
    lines.append("")
    for key, latency in values.items():
        lines.append(row(labels[key], before.get(key), None if baseline_only else latency))
    return "\n".join(lines)


def continuation_prompt(service, task_id, goal, full_prompt=None):
    with service.store.connect() as db:
        db.execute("BEGIN")  # Read evaluation and publication records from one snapshot.
        latest = db.execute("""
            SELECT id, state, assessment FROM evaluations WHERE task_id=? AND role='candidate'
            AND scope='acceptance' ORDER BY created DESC, id DESC LIMIT 1
        """, (task_id,)).fetchone()
        candidate = best_candidate(db, task_id, goal) or latest_baseline(db, task_id)
        contract = service.directory(task_id) / "contract"
        if candidate is not None:
            message = comparison_prompt(db, task_id, contract, goal, candidate, full_prompt)
        else:
            message = full_prompt or objective_prompt(goal, contract)
        if latest is not None:
            result = json.loads(latest["assessment"] or "{}")
            incomplete = (latest["state"] != "finished"
                          or result.get("complete") is not True
                          or result.get("verdict") != "pass")
            if incomplete:
                status = result.get("verdict", latest["state"])
                message += f"\n\nLatest acceptance evaluation {latest['id']}: {status} (no complete passing measurement)."
        return message

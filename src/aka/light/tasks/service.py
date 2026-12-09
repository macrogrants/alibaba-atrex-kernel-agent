"""Durable parent-facing tasks, exact-source evaluations and incremental candidates."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import tempfile
import time
import uuid

from aka.contracts.task import Assessment, EvaluationPlan, ExecutionReceipt, Metric, TaskContext
from .binding import load_adapter, objective, validate_budget, validate_spec
from .content import atomic_json, committed_source, digest, document, identity, initialize_source, materialize, relative, tree
from .store import Store


def assessment(value):
    return Assessment(**{**value, "metrics": tuple(Metric(**m) for m in value.get("metrics", []))})


_NOISY_RESEARCH_PATTERNS = (
    "*.ncu-rep",
    "*.ncu-rep.gz",
    "*.nsys-rep",
    "*.nsys-rep.gz",
    "scratch/research-log.md",
    "scratch/*.log",
)
_SCRATCH_PRUNE_FILE_THRESHOLD = 8
_SCRATCH_PRUNE_BYTES_THRESHOLD = 256 * 1024
_SCRATCH_HELPER_EXTS = (".h", ".hpp", ".cuh", ".json")
_SCRATCH_HELPER_MAX_BYTES = 128 * 1024


def _select_research_files(workspace, research, cache_config):
    from fnmatch import fnmatch
    from aka.light.execution.package import decode_files

    if research.get("source_mode") == "explicit":
        return decode_files(research["files"])
    files = tree(workspace, include_scratch=True)
    files = {name: data for name, data in files.items()
             if not any(fnmatch(name, pattern) for pattern in _NOISY_RESEARCH_PATTERNS)}
    scratch = {name: data for name, data in files.items() if name.startswith("scratch/")}
    if (cache_config.get("research_inputs") != "all"
            and (len(scratch) > _SCRATCH_PRUNE_FILE_THRESHOLD
                 or sum(len(data) for data in scratch.values()) > _SCRATCH_PRUNE_BYTES_THRESHOLD)):
        argv = research.get("argv") or []
        argv_text = "\n".join(str(part) for part in argv)
        normalized_tokens = {str(part).removeprefix("./") for part in argv}
        referenced = {name for name in scratch if name in normalized_tokens or name in argv_text}
        keep = set(referenced)
        if referenced:
            ref_texts = []
            for name in referenced:
                try:
                    ref_texts.append(scratch[name].decode("utf-8", errors="ignore"))
                except Exception:
                    pass
            combined = "\n".join(ref_texts)
            helper_bytes = 0
            for name, data in sorted(scratch.items()):
                if name in keep:
                    continue
                basename = Path(name).name
                stem = Path(name).stem
                if name in combined or basename in combined or (len(stem) >= 4 and stem in combined):
                    keep.add(name)
                elif name.endswith(_SCRATCH_HELPER_EXTS) and helper_bytes + len(data) <= _SCRATCH_HELPER_MAX_BYTES:
                    keep.add(name)
                    helper_bytes += len(data)
        files = {name: data for name, data in files.items() if not name.startswith("scratch/") or name in keep}
    files.update(decode_files(research["files"]))
    return files


@contextmanager
def exclusive(path, *, wait=False):
    with Path(path).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise TaskBusy("This task operation already has a live owner") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class TaskBusy(ValueError):
    """Another owner is completing this operation; task evidence is unchanged."""


class TaskService:
    def __init__(self, root):
        self.store = Store(root)
        self.root = self.store.root

    def directory(self, task_id):
        self.store.task(task_id)
        return self.root / "tasks" / task_id

    def submit(self, spec_path, *, idempotency_key, start=True):
        """Freeze all caller inputs before returning an idempotent, detached task ID."""
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("An explicit idempotency key is required")
        spec_path = Path(spec_path).resolve()
        raw = json.loads(spec_path.read_text())
        if "adapter" not in raw:
            from .api import bind_contract
            with tempfile.TemporaryDirectory(prefix="aka-contract-") as temporary:
                staging = Path(temporary)
                values = {k: raw.get(k) for k in ("contract", "baseline", "seed", "workload", "validation")}
                for key, value in values.items():
                    if isinstance(value, str):
                        values[key] = spec_path.parent / value
                if isinstance(values["contract"], dict):
                    values["contract"] = {**values["contract"],
                        "source": spec_path.parent / values["contract"]["source"]}
                bound = bind_contract(staging, **values)
                spec = {k: v for k, v in raw.items() if k not in {*values, "execution"}}
                spec.update(bound)
                if "execution" in raw:
                    spec["target"] = raw["execution"]
                spec.setdefault("schema_version", 1)
                spec.setdefault("agent", {"runtime": "claude"})
                spec.setdefault("budget", {})
                atomic_json(staging / "task.json", spec)
                return self.submit(staging / "task.json", idempotency_key=idempotency_key, start=start)
        spec = validate_spec(raw)
        bundles = {role: tree(spec_path.parent / spec[role]) for role in ("contract", "seed")}
        bundles["baseline"] = tree(spec_path.parent / spec["baseline"]) if spec.get("baseline") else bundles["seed"]
        normalized = {key: value for key, value in spec.items() if key not in bundles}
        normalized["content"] = {role: identity(files) for role, files in bundles.items()}
        request_digest = digest(normalized)
        task_id = "task-" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:24]
        location = self.root / "tasks" / task_id
        location.parent.mkdir(parents=True, exist_ok=True)
        with self.store.transaction() as db:
            previous = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if previous:
                if previous["request_digest"] != request_digest:
                    raise ValueError("Idempotency key already belongs to different task content")
            else:
                with tempfile.TemporaryDirectory(prefix=".prepare-", dir=location.parent) as temporary:
                    staging = Path(temporary)
                    for role, files in bundles.items():
                        materialize(staging / role, files)
                    adapter = load_adapter(spec["adapter"], staging / "contract")
                    adapter.validate(staging / "contract", spec.get("config", {}))
                    goal = objective(adapter, spec["objective"])
                    module = sys.modules[type(adapter).__module__]
                    adapter_digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                    normalized["adapter_digest"] = adapter_digest
                    normalized["capabilities"] = sorted(adapter.capabilities)
                    normalized["contract_id"] = digest({
                        **{key: value for key, value in normalized.items()
                           if key not in {"content", "budget", "agent", "parent_task", "name", "notes"}},
                        "contract_content": normalized["content"]["contract"]})
                    normalized["instructions"] = adapter.instructions(staging / "contract", spec.get("config", {}))
                    normalized["objective_description"] = goal.describe()
                    normalized["delivery"] = adapter.delivery(staging / "contract", spec.get("config", {}))
                    initialize_source(staging / "workspace", bundles["seed"])
                    atomic_json(staging / "task.json", normalized)
                    if location.exists():
                        raise ValueError("Unregistered task directory exists; inspect it before retrying")
                    os.replace(staging, location)
                db.execute("INSERT INTO tasks(id,request_digest,manifest,state,created) VALUES(?,?,?,'ready',?)",
                           (task_id, request_digest, document(normalized), time.time()))
                self.store.emit(db, task_id, "task_created", {"contract_id": normalized["contract_id"]})
        if start:
            state = self.store.task(task_id)
            if state["control"] == "run" and state["state"] not in {"finished", "cancelled", "awaiting_candidate", "running"}:
                self.start(task_id)
        return self.status(task_id)

    def bind(self, task_id):
        task = self.store.task(task_id)
        root, spec = self.directory(task_id), task["manifest"]
        for role in ("contract", "baseline", "seed"):
            if identity(tree(root / role)) != spec["content"][role]:
                raise ValueError(f"Frozen {role} content changed; create a new task revision")
        adapter = load_adapter(spec["adapter"], root / "contract")
        module = sys.modules[type(adapter).__module__]
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != spec["adapter_digest"]:
            raise ValueError("Adapter implementation changed; use the task's original runtime or create a new task")
        if sorted(adapter.capabilities) != spec["capabilities"]:
            raise ValueError("Adapter capabilities changed")
        return task, adapter, objective(adapter, spec["objective"])

    def status(self, task_id):
        task = self.store.task(task_id)
        with self.store.connect() as db:
            counts = db.execute("""
                SELECT
                    COALESCE(SUM(CASE WHEN role!='research' AND NOT (state='finished' AND COALESCE(json_extract(receipt,'$.payload.submission_not_admitted'),0)=1) THEN 1 ELSE 0 END), 0) AS evals,
                    COALESCE(SUM(CASE WHEN role='research' AND NOT (state='finished' AND COALESCE(json_extract(receipt,'$.payload.submission_not_admitted'),0)=1) THEN 1 ELSE 0 END), 0) AS execs,
                    COALESCE(SUM(CASE WHEN state!='finished' THEN 1 ELSE 0 END), 0) AS pending
                FROM evaluations WHERE task_id=?
            """, (task_id,)).fetchone()
            count, executions, pending = counts["evals"], counts["execs"], counts["pending"]
            submissions = db.execute("SELECT count(*) FROM submissions WHERE task_id=?", (task_id,)).fetchone()[0]
        if task["state"] in {"pausing", "cancelling"} and not pending:
            try:
                with exclusive(self.directory(task_id) / "worker.lock"):
                    state = "paused" if task["control"] == "pause" else "cancelled"
                    self.store.state(task_id, state)
                    task["state"] = state
            except ValueError:
                pass
        return {key: task[key] for key in ("id", "state", "control", "episodes", "tokens", "stop_reason")} | {
            "contract_id": task["manifest"]["contract_id"], "evaluations": count,
            "executions": executions, "candidates": submissions, "budget": task["manifest"].get("budget", {}),
            "workspace": str(self.directory(task_id) / "workspace")}

    def events(self, task_id, *, after=0, tail=None, kind=None):
        return self.store.events(task_id, after, tail=tail, kind=kind)

    def start(self, task_id, *, recover=False):
        task = self.store.task(task_id)
        if task["state"] in {"finished", "cancelled"}:
            raise ValueError("Finished tasks require a new task revision to continue")
        if task["control"] != "run" and not recover:
            raise ValueError("Task is paused/cancelled; explicitly resume a paused task before starting")
        directory = self.directory(task_id)
        # The worker lock is authoritative after crashes; a stale state string is not.
        with (directory / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"task_id": task_id, "already_running": True}
            fcntl.flock(lock, fcntl.LOCK_UN)
        with (directory / "worker.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-m", "aka.light.tasks.cli", "--root", str(self.root),
                                        "work", task_id], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                       start_new_session=True)
        threading.Thread(target=process.wait, daemon=True).start()
        return {"task_id": task_id, "pid": process.pid}

    def control(self, task_id, action, *, budget=None):
        task = self.store.task(task_id)
        if action not in {"pause", "resume", "cancel"}:
            raise ValueError("Control must be pause, resume or cancel")
        if budget is not None:
            if action != "resume":
                raise ValueError("Budget updates accompany resume")
            validate_budget(budget)
        if task["control"] == "cancel":
            if action != "cancel":
                raise ValueError("Cancelled tasks retain candidates; continuation requires a new task")
            if task["state"] != "cancelled":
                self.start(task_id, recover=True)
            return self.status(task_id)
        with self.store.transaction() as db:
            row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row["control"] == "cancel":
                raise ValueError("Task was cancelled concurrently")
            if budget is not None:
                manifest = json.loads(row["manifest"])
                manifest["budget"] = {**manifest.get("budget", {}), **budget}
                db.execute("UPDATE tasks SET manifest=? WHERE id=?", (document(manifest), task_id))
                self.store.emit(db, task_id, "budget_updated", {"budget": manifest["budget"]})
            control = "run" if action == "resume" else action
            db.execute("UPDATE tasks SET control=? WHERE id=?", (control, task_id))
            if action == "resume" and row["state"] == "finished":
                db.execute("UPDATE tasks SET state='ready',stop_reason='' WHERE id=?", (task_id,))
            pending = db.execute("SELECT count(*) FROM evaluations WHERE task_id=? AND state!='finished'", (task_id,)).fetchone()[0]
            self.store.emit(db, task_id, "control_requested", {"action": action})
        if action == "resume":
            self.start(task_id)
        elif pending or row["state"] in {"running", "pausing", "cancelling"}:
            self.store.state(task_id, "pausing" if action == "pause" else "cancelling")
            if pending:
                self.start(task_id, recover=True)
        else:
            self.store.state(task_id, "paused" if action == "pause" else "cancelled")
        return self.status(task_id)

    def command(self, task_id, *, argv=None, files=None, outputs=None, environment=None, execution_id=None, launch_mode=None, source_mode=None, _wait=False):
        """Execute a research command through the task's selected Executor."""
        if execution_id:
            record = self.store.evaluation(execution_id)
            if record["task_id"] != task_id or record["role"] != "research":
                raise ValueError("Execution belongs to another task or is not a research command")
            if any(value is not None for value in (argv, files, outputs, environment, launch_mode, source_mode)):
                raise ValueError("Recovery uses only the original execution ID")
            record = self.measure(task_id, evaluation_id=execution_id, _wait=_wait)
        else:
            if not isinstance(argv, list) or not argv or not all(isinstance(v, str) for v in argv):
                raise ValueError("Execution requires a command argv")
            for path in [*(files or {}), *(outputs or [])]:
                relative(path)
            research={"argv":argv,"files":files or {},"outputs":outputs or [],"environment":environment or {}}
            if source_mode is not None:
                if source_mode not in {'workspace','explicit'}:raise ValueError('Invalid research source mode')
                research['source_mode']=source_mode
            target=self.store.task(task_id)['manifest']['target']
            distributed=target.get('backend')=='remote' and target.get('config',{}).get('distributed')
            if launch_mode is not None and (launch_mode not in {'command','ranks'} or not distributed):
                raise ValueError('Launch mode requires a configured REMOTE distributed task')
            if distributed:research['launch_mode']=launch_mode or 'command'
            record = self.measure(task_id, _research=research, _wait=_wait)
        return {"execution_id": record["id"], "job_id": record["job_id"],
                "source_id": record["candidate_id"], "receipt": record["receipt"]}

    def cancel_evaluation(self, task_id, evaluation_id):
        """Request cancellation of a single in-flight evaluation without cancelling the task."""
        root = self.directory(task_id)
        record = self.store.evaluation(evaluation_id)
        if record["task_id"] != task_id:
            raise ValueError("Evaluation belongs to another task")
        if record["state"] == "finished" or record["assessment"]:
            return {"evaluation_id": evaluation_id, "state": record["state"], "cancelled": False}
        marker = root / "evaluations" / evaluation_id / ".cancel"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        with self.store.transaction() as db:
            self.store.emit(db, task_id, "evaluation_cancel_requested", {"evaluation_id": evaluation_id})
        return {"evaluation_id": evaluation_id, "state": record["state"], "cancelled": True}

    def artifact(self,task_id,artifact_id,offset=0,size=500000):
        """Read only an artifact declared by this task; never arbitrary CAS data."""
        from aka.light.execution.remote_cache import Store as ContentStore,valid_hash
        from aka.light.execution.remote_pool import state_root,PoolDriver
        import base64
        valid_hash(artifact_id)
        if type(offset) is not int or offset<0 or type(size) is not int or not 0<size<=500000:raise ValueError('Invalid artifact read range')
        task=self.store.task(task_id);found=None
        with self.store.connect() as db:
            rows=db.execute('SELECT id,job_id,receipt FROM evaluations WHERE task_id=? AND instr(receipt,?)>0',(task_id,artifact_id)).fetchall()
        for row in rows:
            payload=json.loads(row['receipt'])['payload']
            for name,entry in payload.get('artifacts',{}).items():
                if entry.get('artifact_id')==artifact_id:found=(row,payload,name,entry);break
            if found:break
        if not found:raise ValueError('Artifact does not belong to this task')
        row,payload,name,entry=found;store=ContentStore(state_root()/'artifact-v2')
        if not store.has(artifact_id,entry['bytes']):
            # Rehydrate a locally evicted artifact from its original completed
            # attempt. This path only reads; it never launches a GPU command.
            from aka.light.execution.remote import Executor
            from aka.light.execution.contract import CommandSpec
            directory=self.directory(task_id)/'evaluations'/row['id']
            e=Executor(target=task['manifest']['target'],directory=directory,execution_id=row['id'],previous_job=row['job_id'],
                       on_job=lambda _:None,control=lambda:'run')
            driver=PoolDriver(e,CommandSpec(directory,('unused',)))
            attempt=payload.get('pool',{}).get('attempt',payload.get('attempt'))
            if type(attempt) is not int or attempt<1:raise ValueError('Original pooled artifact attempt is missing')
            e.root=driver.pool_root+'/jobs/'+row['job_id']+'/attempt-'+str(attempt)
            remote=name[4:] if name.startswith('aka-distributed/') else 'workspace/'+name
            from aka.light.execution.remote import MAX_ARTIFACT_BYTES
            if entry.get('remote_only') or entry['bytes']>MAX_ARTIFACT_BYTES:
                return e._artifact_range(remote,entry,offset,size)
            data=e._download(remote,required=True)
            if len(data)!=entry['bytes'] or hashlib.sha256(data).hexdigest()!=artifact_id:raise ValueError('Original artifact changed')
            store.put(data)
        data=store.get(artifact_id)
        if offset>len(data):raise ValueError('Artifact offset exceeds size')
        return {'artifact_id':artifact_id,'bytes':len(data),'offset':offset,
                'base64':base64.b64encode(data[offset:offset+size]).decode()}

    def abandon_unadmitted_research(self, task_id, evaluation_id):
        """Finalize a stale research row that failed before remote job acceptance."""
        root = self.directory(task_id)
        with exclusive(root / "measurement.lock", wait=True):
            record = self.store.evaluation(evaluation_id)
            if record["task_id"] != task_id or record["role"] != "research":
                raise ValueError("Evaluation is not a research execution of this task")
            if record["state"] == "finished" or record["job_id"] or record["receipt"]:
                return record
            receipt = ExecutionReceipt("failed", {
                "submission_not_admitted": True,
                "error": {"code": "infra/submission_interrupted", "message": "Research submission interrupted before job acceptance"},
            })
            result = Assessment("unknown", False, reason="Research submission interrupted before job acceptance",
                                failure_kind="infrastructure")
            with self.store.transaction() as db:
                db.execute("UPDATE evaluations SET state='finished',receipt=?,assessment=? WHERE id=?",
                           (document(asdict(receipt)), document(asdict(result)), evaluation_id))
                self.store.emit(db, task_id, "evaluation_finished", {
                    "evaluation_id": evaluation_id, "verdict": result.verdict, "complete": False, "eligible": False})
            return self.store.evaluation(evaluation_id)

    def measure(self, task_id, *, role="candidate", scope="acceptance", evaluation_id=None, _research=None, _wait=False):
        if role not in {"candidate", "baseline"}:
            raise ValueError("Measurement role must be candidate or baseline")
        root = self.directory(task_id)
        if evaluation_id:
            record = self.store.evaluation(evaluation_id)
            if record["task_id"] != task_id:
                raise ValueError("Evaluation belongs to another task")
            if record["assessment"]:
                return record
        with exclusive(root / "measurement.lock", wait=_wait):
            task, adapter, goal = self.bind(task_id)
            spec = task["manifest"]
            recover_unrecorded = False
            if not evaluation_id and _research is None and scope not in adapter.capabilities:
                raise ValueError(f"Adapter does not support {scope}")
            if not evaluation_id and task["control"] != "run":
                raise ValueError("Task is paused or cancelled")
            if evaluation_id:
                record = self.store.evaluation(evaluation_id)
                if record["task_id"] != task_id:
                    raise ValueError("Evaluation belongs to another task")
                if record["assessment"]:
                    return record
                if record["state"] in {"unknown", "submitting", "running"} and not record["job_id"] and not record["receipt"]:
                    if spec['target']['backend']=='remote' and spec['target'].get('config',{}).get('uid'):
                        recover_unrecorded = True
                    elif spec['target']['backend'] == 'agate' and task["control"] == "run":
                        # Agate submissions carry a deterministic idempotency_key (evaluation_id or
                        # persisted OSS wire digest), so retrying under active run control is idempotent.
                        pass
                    else:
                        raise ValueError("Submission outcome is unknown; inspect the original idempotency key before recovery")
                candidate_id, revision, scope, role = (record[k] for k in ("candidate_id", "revision", "scope", "role"))
                plan = EvaluationPlan(**record["plan"])
            else:
                if _research is not None:
                    role, scope = "research", "research"
                    cache = spec['target'].get('config', {}).get('cache', {})
                    files = _select_research_files(root / "workspace", _research, cache)
                    revision = "research:" + identity(files)
                elif role == "candidate":
                    revision, files = committed_source(root / "workspace")
                else:
                    files = tree(root / "baseline")
                    revision = "baseline:" + identity(files)
                candidate_id = identity(files)
                source = root / "sources" / candidate_id
                from .content import atomic_snapshot
                target_config=spec['target'].get('config',{})
                use_content=target_config.get('cache',{}).get('mode','cas')!='inline'
                if use_content:
                    from aka.light.execution.remote_cache import Store as ContentStore
                    store=ContentStore(self.root/'content-v2');mid=store.put_files(files)
                    if not source.exists():store.materialize(mid,source)
                else:atomic_snapshot(source, files, include_ignored=role=='research')
                context = TaskContext(root / "contract", source, spec.get("config", {}), spec["target"], scope)
                from aka.light.execution.package import encode_files, with_bench
                plan = (EvaluationPlan("command", {**_research, "files": encode_files(files)})
                        if _research is not None else adapter.prepare(context))
                if not isinstance(plan, EvaluationPlan):
                    raise TypeError("Adapter.prepare must return EvaluationPlan")
                if plan.kind == "command":
                    plan = replace(plan, request=with_bench(plan.request))
                    if role == "baseline":
                        python_bin = sys.executable if spec["target"]["backend"] == "local" else "python3"
                        req = dict(plan.request)
                        req["argv"] = [python_bin, ".aka-runtime/aka/hardware.py", *req["argv"]]
                        plan = replace(plan, request=req)
                if use_content and plan.kind=='command':
                    from aka.light.execution.remote_cache import Store as ContentStore
                    from aka.light.execution.package import decode_files
                    request=dict(plan.request)
                    request['files_ref']=ContentStore(self.root/'content-v2').put_files(decode_files(request.pop('files')))
                    plan=EvaluationPlan('command',request)
                from .execution import validate_plan
                validate_plan(plan, spec["target"])
                evaluation_id = "eval-" + uuid.uuid4().hex
                with self.store.transaction() as db:
                    count = db.execute("""
                        SELECT count(*) FROM evaluations
                        WHERE task_id=? AND (role='research')=?
                          AND NOT (state='finished' AND COALESCE(json_extract(receipt,'$.payload.submission_not_admitted'),0)=1)
                    """, (task_id, role == "research")).fetchone()[0]
                    budget_key = "executions" if role == "research" else "evaluations"
                    if count >= spec.get("budget", {}).get(budget_key, 100):
                        raise ValueError(f"Task {budget_key} budget exhausted")
                    db.execute("INSERT INTO evaluations(id,task_id,candidate_id,revision,scope,role,state,plan,created) VALUES(?,?,?,?,?,?,'prepared',?,?)",
                               (evaluation_id, task_id, candidate_id, revision, scope, role, document(asdict(plan)), time.time()))
                    self.store.emit(db, task_id, "evaluation_prepared", {"evaluation_id": evaluation_id, "candidate_id": candidate_id})
                record = self.store.evaluation(evaluation_id)
            source = root / "sources" / candidate_id
            if identity(tree(source,include_ignored=role=='research',allow_empty=role=='research')) != candidate_id:
                raise ValueError("Frozen candidate source changed")
            context = TaskContext(root / "contract", source, spec.get("config", {}), spec["target"], scope)
            if plan.kind=='command' and plan.request.get('files_ref'):
                from aka.light.execution.remote_cache import Store as ContentStore
                content_store=ContentStore(self.root/'content-v2')
                try:
                    frozen=content_store.load(plan.request['files_ref'])
                    intact=all(content_store.has(e['sha256'],e['bytes']) for e in frozen['files'].values())
                except (FileNotFoundError,ValueError):intact=False
                if not intact:
                    # Recover only from the frozen source/contract, never the
                    # live Agent workspace. Verify the exact original manifest.
                    if role=='research':recovered=tree(source,include_ignored=True,allow_empty=True)
                    else:
                        from aka.light.execution.package import decode_files
                        recovered=decode_files(adapter.prepare(context).request['files'])
                    if content_store.put_files(recovered)!=plan.request['files_ref']:raise ValueError('Frozen execution dependencies cannot be restored exactly')
            from .execution import execute
            with self.store.transaction() as db:
                db.execute("UPDATE evaluations SET state='submitting' WHERE id=? AND job_id=''", (evaluation_id,))
            try:
                if record["receipt"]:
                    receipt = ExecutionReceipt(**record["receipt"])
                else:
                    cancel_marker = root / "evaluations" / evaluation_id / ".cancel"

                    def execution_control():
                        task_control = self.store.task(task_id)["control"]
                        if task_control != "run":
                            return task_control
                        return "cancel" if cancel_marker.exists() else "run"

                    receipt = execute(plan, spec["target"], root / "evaluations" / evaluation_id,
                                      evaluation_id, record["job_id"],
                                      lambda job: self.store.save_job(evaluation_id, job),
                                      execution_control,
                                      **({'recover_unrecorded':True} if recover_unrecorded else {}))
                    with self.store.transaction() as db:
                        db.execute("UPDATE evaluations SET receipt=? WHERE id=?", (document(asdict(receipt)), evaluation_id))
                # Do not let evaluator bugs turn execution failures into passing evidence.
                if role == "research":
                    result = Assessment("unknown", False, reason="Research execution; not acceptance evidence")
                else:
                    result = adapter.interpret(context, receipt)
                    if not isinstance(result, Assessment):
                        raise TypeError("Adapter.interpret must return Assessment")
                    if receipt.status != "completed":
                        from .failures import execution_failure
                        failed = execution_failure(receipt)
                        if result.verdict != "fail" or failed.failure_kind in {"infrastructure", "unknown"}:
                            result = failed
                    if role == "baseline":
                        from aka.hardware import extract_hardware_info, hardware_info_from_environment
                        payload_res = receipt.payload.get("result") or receipt.payload
                        hw = extract_hardware_info(payload_res.get("stdout", "")) if isinstance(payload_res, dict) else None
                        if not hw and isinstance(payload_res, dict):
                            env_info = payload_res.get("environment") or receipt.payload.get("environment")
                            if isinstance(env_info, dict):
                                hw = hardware_info_from_environment(env_info)
                        if hw and "hardware" not in result.details:
                            result = replace(result, details={**result.details, "hardware": hw})
                policy = spec.get("config", {}).get("implementation", {})
                if role == "candidate" and scope == "acceptance" and policy and result.verdict == "pass" and result.complete:
                    from .implementation import check
                    # Formal review uses the same token admission budget as research.
                    current = self.store.task(task_id)
                    limit = current["manifest"].get("budget", {}).get("tokens")
                    review_path = root / "evaluations" / evaluation_id / "implementation.json"
                    cached = json.loads(review_path.read_text()) if review_path.exists() else {}
                    needs_agent = (policy.get("framework") or policy.get("self_authored")) and not cached.get("complete")
                    if limit is not None and needs_agent:
                        if current["tokens"] >= limit:
                            raise ValueError("Implementation review admission budget exhausted; extend the task budget")
                        with self.store.connect() as db:
                            unknown = db.execute("SELECT 1 FROM events WHERE task_id=? AND kind='implementation_review' AND json_extract(data,'$.usage.measurement') IS NOT NULL AND json_extract(data,'$.usage.total_tokens') IS NULL LIMIT 1", (task_id,)).fetchone()
                        if unknown:
                            raise ValueError("Prior implementation review has unknown token usage")
                    review = check(source, policy, contract_id=spec["contract_id"], source_id=candidate_id,
                        directory=root / "evaluations" / evaluation_id, agent_config=spec.get("agent", {}),
                        instructions=spec["instructions"])
                    with self.store.transaction() as db:
                        prior = db.execute("SELECT 1 FROM events WHERE task_id=? AND kind='implementation_review' AND json_extract(data,'$.review_id')=?",
                                           (task_id, review["review_id"])).fetchone()
                        if not prior:
                            db.execute("UPDATE tasks SET tokens=tokens+? WHERE id=?", (review["usage"].get("total_tokens") or 0, task_id))
                            self.store.emit(db, task_id, "implementation_review", {"evaluation_id": evaluation_id, **review})
                    if not review["complete"]:
                        # Keep the GPU receipt. Explicit recovery retries only review.
                        raise RuntimeError("Implementation review interrupted: " + "; ".join(review["errors"]))
                    result = replace(result, details={**result.details, "implementation": review})
                    if not review["passed"]:
                        result = replace(result, verdict="fail",
                            reason="; ".join(review["errors"]), failure_kind="implementation")
                self.bind(task_id)
                if identity(tree(source,include_ignored=role=='research',allow_empty=role=='research')) != candidate_id:
                    raise ValueError("Candidate snapshot changed during evaluation")
                with self.store.transaction() as db:
                    db.execute("UPDATE evaluations SET state='finished',receipt=?,assessment=? WHERE id=?",
                               (document(asdict(receipt)), document(asdict(result)), evaluation_id))
                    self.store.emit(db, task_id, "evaluation_finished", {"evaluation_id": evaluation_id,
                        "verdict": result.verdict, "complete": result.complete,
                        "eligible": result.verdict == "pass" and result.complete and goal.eligible(result)})
            except BaseException as error:
                with self.store.transaction() as db:
                    db.execute("UPDATE evaluations SET state='unknown' WHERE id=?", (evaluation_id,))
                    self.store.emit(db, task_id, "evaluation_interrupted", {"evaluation_id": evaluation_id, "error": type(error).__name__})
                raise
            return self.store.evaluation(evaluation_id)

    def submit_candidate(self, task_id, evaluation_id):
        task, adapter, goal = self.bind(task_id)
        record = self.store.evaluation(evaluation_id)
        if record["task_id"] != task_id or record["role"] != "candidate" or record["scope"] != "acceptance":
            raise ValueError("Submission requires this task's candidate acceptance evaluation")
        if record["state"] != "finished" or not record["assessment"]:
            raise ValueError("Submission requires a completed assessment")
        result = assessment(record["assessment"])
        if result.verdict != "pass" or not result.complete or not goal.eligible(result):
            raise ValueError("Candidate does not satisfy validation, coverage or objective constraints")
        if task["manifest"].get("config", {}).get("implementation"):
            review = result.details.get("implementation", {})
            if not (review.get("complete") and review.get("passed") and review.get("source_id") == record["candidate_id"]
                    and review.get("contract_id") == task["manifest"]["contract_id"]):
                raise ValueError("Candidate requires matching implementation acceptance evidence")
        root = self.directory(task_id)
        if identity(tree(root / "sources" / record["candidate_id"])) != record["candidate_id"]:
            raise ValueError("Candidate evidence source is corrupt")
        submission_id = "candidate-" + digest({"task": task_id, "evaluation": evaluation_id})[:24]
        with self.store.transaction() as db:
            cursor = db.execute("INSERT OR IGNORE INTO submissions VALUES(?,?,?,?,?,?)",
                (submission_id, task_id, record["candidate_id"], evaluation_id, record["revision"], time.time()))
            if cursor.rowcount:
                self.store.emit(db, task_id, "candidate_available", {"candidate_id": submission_id,
                    "source_id": record["candidate_id"], "evaluation_id": evaluation_id})
        return {"candidate_id": submission_id, "source_id": record["candidate_id"], "evaluation_id": evaluation_id}

    def results(self, task_id, *, summary=False, top=None, evaluation_id=None, candidate_id=None):
        task, adapter, goal = self.bind(task_id)
        if top is not None and (type(top) is not int or top <= 0):
            raise ValueError("top must be a positive integer")
        with self.store.connect() as db:
            rows = [dict(row) for row in db.execute("SELECT * FROM submissions WHERE task_id=? ORDER BY created,id", (task_id,))]
            evaluation_rows = [dict(row) for row in db.execute(
                "SELECT id,role,candidate_id,revision,scope,state,job_id,assessment FROM evaluations WHERE task_id=? ORDER BY created,id", (task_id,))]
        for row in evaluation_rows:
            row["assessment"] = json.loads(row["assessment"]) if row["assessment"] else None
        if evaluation_id is not None:
            match = next((row for row in evaluation_rows if row["id"] == evaluation_id), None)
            if match is None:
                raise ValueError("Unknown evaluation")
            return {"task_id": task_id, "evaluation": match}
        eval_by_id = {row["id"]: row for row in evaluation_rows}
        values = []
        for row in rows:
            record = eval_by_id.get(row["evaluation_id"]) or self.store.evaluation(row["evaluation_id"])
            values.append({**row, "assessment": record["assessment"]})
        if candidate_id is not None:
            match = next((row for row in values if row["id"] == candidate_id), None)
            if match is None:
                raise ValueError("Unknown accepted candidate")
            return {"task_id": task_id, "candidate": match}
        frontier = [row for row in values if not any(
            other["id"] != row["id"] and goal.compare(assessment(other["assessment"]), assessment(row["assessment"])) == "better"
            for other in values)]
        if not summary and top is None:
            return {"task_id": task_id, "contract_id": task["manifest"]["contract_id"],
                    "objective": goal.describe(), "candidates": values, "frontier": [r["id"] for r in frontier],
                    "evaluations": evaluation_rows}

        from .continuation import aggregate, latencies, shape_column
        frontier_ids = [r["id"] for r in frontier]
        frontier_set = set(frontier_ids)

        def metric_summary(raw_assessment, *, include_cases=False):
            if not raw_assessment:
                return {}
            parsed = assessment(raw_assessment)
            info = {"verdict": parsed.verdict, "complete": parsed.complete}
            if parsed.reason:
                info["reason"] = parsed.reason
            per_case = latencies(parsed)
            if per_case:
                info["geomean_us"] = round(aggregate(parsed, per_case), 3)
                if include_cases:
                    info["latencies_us"] = {k: round(v, 3) for k, v in per_case.items()}
            elif parsed.metrics:
                info["metrics"] = [
                    {k: v for k, v in asdict(m).items() if v != ""}
                    for m in parsed.metrics[:8]
                ]
            return info

        def sort_key(row):
            parsed = assessment(row["assessment"])
            per_case = latencies(parsed)
            if per_case:
                primary = aggregate(parsed, per_case)
            elif parsed.metrics:
                primary = parsed.metrics[0].value
            else:
                primary = float("inf")
            return (0 if row["id"] in frontier_set else 1, primary, row["created"], row["id"])

        def compact_candidate(row, *, include_cases=False):
            return {
                "id": row["id"],
                "evaluation_id": row["evaluation_id"],
                "candidate_id": row["candidate_id"],
                "revision": row["revision"],
                "in_frontier": row["id"] in frontier_set,
                **metric_summary(row["assessment"], include_cases=include_cases),
            }

        ranked = sorted(values, key=sort_key)
        top_n = top if top is not None else 5
        published_eval_ids = {row["evaluation_id"] for row in values}
        unsubmitted = []
        baseline_summary = None
        for row in evaluation_rows:
            raw = row["assessment"]
            if not raw:
                continue
            parsed = assessment(raw)
            if (row["role"] == "baseline" and row["scope"] == "acceptance"
                    and row["state"] == "finished" and parsed.verdict == "pass" and parsed.complete):
                baseline_summary = {"evaluation_id": row["id"], **metric_summary(raw, include_cases=True)}
            elif (row["role"] == "candidate" and row["scope"] == "acceptance"
                    and row["state"] == "finished" and parsed.verdict == "pass" and parsed.complete
                    and row["id"] not in published_eval_ids and goal.eligible(parsed)):
                unsubmitted.append({
                    "id": row["id"],
                    "candidate_id": row["candidate_id"],
                    "revision": row["revision"],
                    **metric_summary(raw, include_cases=False),
                })
        recent = [
            {
                "id": row["id"],
                "role": row["role"],
                "scope": row["scope"],
                "state": row["state"],
                "revision": row["revision"],
                **metric_summary(row["assessment"], include_cases=False),
            }
            for row in evaluation_rows[-5:]
        ]
        summary_payload = {
            "task_id": task_id,
            "contract_id": task["manifest"]["contract_id"],
            "objective": goal.describe(),
            "counts": {"candidates": len(values), "evaluations": len(evaluation_rows), "frontier": len(frontier)},
            "frontier": frontier_ids,
            "baseline": baseline_summary,
            "frontier_candidates": [compact_candidate(r, include_cases=True) for r in frontier],
            "top_candidates": [compact_candidate(r, include_cases=False) for r in ranked[:top_n]],
            "unsubmitted_passing": unsubmitted,
            "recent_evaluations": recent,
        }
        best_row = ranked[0] if ranked else None
        if best_row is not None:
            best_parsed = assessment(best_row["assessment"])
            best_cases = latencies(best_parsed)
            if best_cases:
                base_cases = {}
                base_gm = None
                for row in reversed(evaluation_rows):
                    raw = row["assessment"]
                    if (row["role"] == "baseline" and row["scope"] == "acceptance"
                            and row["state"] == "finished" and raw):
                        parsed_base = assessment(raw)
                        if parsed_base.verdict == "pass" and parsed_base.complete:
                            base_cases = latencies(parsed_base)
                            if base_cases:
                                base_gm = aggregate(parsed_base, base_cases)
                            break
                best_gm = aggregate(best_parsed, best_cases)
                heading, labels = shape_column(self.directory(task_id) / "contract", best_cases)
                comp = {
                    "best_geomean_us": round(best_gm, 3),
                    **({"shape_header": heading} if heading != "Shape" else {}),
                    "shapes": [
                        {
                            "case": key,
                            "label": labels.get(key, key),
                            **({"baseline_us": round(base_cases[key], 3)} if key in base_cases else {}),
                            "best_us": round(val, 3),
                            **({"speedup": round(base_cases[key] / val, 3)} if key in base_cases and val > 0 else {}),
                        }
                        for key, val in best_cases.items()
                    ],
                }
                if base_gm is not None and best_gm > 0:
                    comp["baseline_geomean_us"] = round(base_gm, 3)
                    comp["speedup_vs_baseline"] = round(base_gm / best_gm, 3)
                summary_payload["shape_comparison"] = comp
        feedback = self.parent_feedback(task_id)
        if feedback:
            summary_payload["parent_feedback"] = feedback
        return summary_payload

    def parent_feedback(self, task_id, *, limit=5):
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT seq, data FROM events WHERE task_id=? AND kind='integration_feedback' ORDER BY seq DESC LIMIT ?",
                (task_id, limit),
            ).fetchall()
        return [{"seq": row["seq"], **json.loads(row["data"])} for row in reversed(rows)]

    def measurement_comparison(self, task_id, evaluation_record):
        """Compact baseline/best per-shape comparison for a passing acceptance measurement."""
        raw = evaluation_record.get("assessment")
        if not raw or evaluation_record.get("state") != "finished":
            return None
        current = assessment(raw)
        if current.verdict != "pass" or not current.complete:
            return None
        from .continuation import aggregate, best_candidate, latest_baseline, latencies, shape_column
        cur_cases = latencies(current)
        if not cur_cases:
            return None
        _, _, goal = self.bind(task_id)
        with self.store.connect() as db:
            base_row = latest_baseline(db, task_id)
            best_row = best_candidate(db, task_id, goal)
        cur_gm = aggregate(current, cur_cases)
        base_cases, base_gm = {}, None
        if base_row and base_row["assessment"]:
            parsed_base = assessment(json.loads(base_row["assessment"]))
            base_cases = latencies(parsed_base)
            if base_cases:
                base_gm = aggregate(parsed_base, base_cases)
        best_cases, best_gm, is_new_best = {}, None, False
        if best_row and best_row["assessment"]:
            parsed_best = assessment(json.loads(best_row["assessment"]))
            best_cases = latencies(parsed_best)
            if best_cases:
                best_gm = aggregate(parsed_best, best_cases)
            is_new_best = best_row["id"] == evaluation_record["id"]
        heading, labels = shape_column(self.directory(task_id) / "contract", cur_cases)
        result = {
            "current_geomean_us": round(cur_gm, 3),
            "is_new_best": is_new_best,
            **({"shape_header": heading} if heading != "Shape" else {}),
            "shapes": [
                {
                    "case": key,
                    "label": labels.get(key, key),
                    **({"baseline_us": round(base_cases[key], 3)} if key in base_cases else {}),
                    **({"best_us": round(best_cases[key], 3)} if key in best_cases else {}),
                    "current_us": round(val, 3),
                    **({"speedup_vs_baseline": round(base_cases[key] / val, 3)} if key in base_cases and val > 0 else {}),
                }
                for key, val in cur_cases.items()
            ],
        }
        if base_gm is not None and cur_gm > 0:
            result["baseline_geomean_us"] = round(base_gm, 3)
            result["speedup_vs_baseline"] = round(base_gm / cur_gm, 3)
        if best_gm is not None:
            result["best_geomean_us"] = round(best_gm, 3)
        return result

    def feedback(self, task_id, candidate_id, value):
        if candidate_id not in {r["id"] for r in self.results(task_id)["candidates"]}:
            raise ValueError("Feedback must identify an accepted task candidate")
        with self.store.transaction() as db:
            self.store.emit(db, task_id, "integration_feedback", {"candidate_id": candidate_id, "feedback": value})

    def export(self, task_id, candidate_id, destination):
        task, adapter, goal = self.bind(task_id)
        result = next((r for r in self.results(task_id)["candidates"] if r["id"] == candidate_id), None)
        if result is None:
            raise ValueError("Unknown accepted candidate")
        target = Path(destination).resolve()
        if target.exists():
            raise ValueError("Export destination must not exist")
        source = self.directory(task_id) / "sources" / result["candidate_id"]
        files = tree(source)
        if identity(files) != result["candidate_id"]:
            raise ValueError("Candidate source identity mismatch")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".export-", dir=target.parent) as temporary:
            staging = Path(temporary)
            materialize(staging / "source", files)
            materialize(staging / "contract", tree(self.directory(task_id) / "contract"))
            atomic_json(staging / "task.json", task["manifest"])
            atomic_json(staging / "candidate.json", result)
            atomic_json(staging / "evaluation.json", self.store.evaluation(result["evaluation_id"]))
            atomic_json(staging / "delivery.json", task["manifest"]["delivery"])
            os.replace(staging, target)
        return {"path": str(target), "candidate_id": candidate_id}

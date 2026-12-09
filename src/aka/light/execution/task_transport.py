"""Durable execution receipts. Domain result parsing belongs to task adapters."""
from __future__ import annotations
import subprocess
import os
import random
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from aka.contracts.task import ExecutionReceipt
from aka.light.tasks.content import materialize
from .package import decode_files


def validate_plan(plan, target):
    allowed = ({"local", "command"} if target["backend"] == "local" else
               {"command"} if target["backend"] == "remote" else {"eval", "dev", "command"})
    if plan.kind not in allowed:
        if target["backend"] == "remote":
            raise ValueError("REMOTE requires a command plan; use a command contract")
        raise ValueError("Unsupported execution operation; GPU plans use eval or dev. "
                         "Run profiling, compilation and disassembly as dev commands.")


def gateway_client(target):
    # Keep client-version-specific credential resolution in the transport boundary.
    # Credentials are never copied into task manifests, plans or Agent workspaces.
    from atrex_gateway_client.cli import _resolve
    from atrex_gateway_client.client import Client
    url, auth = _resolve(SimpleNamespace(url=target.get("url"), profile=target.get("profile", "prod"),
                                        token=None, ak=None, sk=None))
    return Client(url, auth=auth, timeout=45, transport_retries=2)


_TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 503, 504})


def _is_transient_gateway_error(error):
    import importlib
    import sys
    gw_errors = sys.modules.get("atrex_gateway_client.errors")
    if gw_errors is None:
        try:
            gw_errors = importlib.import_module("atrex_gateway_client.errors")
        except ImportError:
            return False
    gateway_error = getattr(gw_errors, "GatewayError", None)
    transport_error = getattr(gw_errors, "TransportError", None)
    if transport_error is not None and isinstance(error, transport_error):
        return True
    if gateway_error is not None and isinstance(error, gateway_error):
        return getattr(error, "status", None) in _TRANSIENT_HTTP_STATUSES
    return False


def _retry_delay(error, attempt, *, base_delay=1.0, max_delay=30.0):
    retry_after = getattr(error, "retry_after_s", None)
    if isinstance(retry_after, (int, float)) and retry_after > 0:
        floor = min(max_delay, float(retry_after))
    else:
        floor = min(max_delay, base_delay * (2 ** attempt))
    return random.uniform(floor * 0.5, min(max_delay, floor * 1.5))


def _call_with_retry(fn, *, control, deadline, max_retries=5, base_delay=1.0, max_delay=30.0):
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as error:
            if not _is_transient_gateway_error(error) or attempt >= max_retries:
                raise
            if control() != "run":
                raise
            delay = _retry_delay(error, attempt, base_delay=base_delay, max_delay=max_delay)
            if time.monotonic() + delay >= deadline:
                raise
            time.sleep(delay)
            if control() != "run":
                raise


def execute(plan, target, directory, evaluation_id, previous_job, on_job, control, *, recover_unrecorded=False):
    validate_plan(plan, target)
    if recover_unrecorded and (target['backend'] != 'remote' or previous_job):
        raise ValueError('Unrecorded recovery requires REMOTE and an absent saved handle')
    request = dict(plan.request)
    if not previous_job and control() != "run" and not recover_unrecorded:
        return ExecutionReceipt("cancelled", {"reason": "Stopped before execution admission"})
    if plan.kind == "command":
        from aka.light.execution.contract import CommandSpec, validate_executor
        from aka.light.execution.task import TaskExecutor
        from importlib.metadata import entry_points
        # Keep persisted transport handles/artifacts out of recovered source inputs.
        workspace = Path(directory) / "input" if target["backend"] == "remote" or request.get("files_ref") else Path(directory)
        runtime = decode_files(request["runtime_files"]) if "runtime_files" in request else None
        if request.get('files_ref'):
            from .remote_cache import Store
            directory=Path(directory)
            if directory.parent.name!='evaluations' or directory.parents[2].name!='tasks':raise ValueError('Content reference outside a task evaluation')
            store=Store(directory.parents[3]/'content-v2')
            declared_files=store.files(request['files_ref'])
            if not workspace.exists():
                store.materialize(request['files_ref'],workspace)
                if runtime and target["backend"] != "remote":
                    materialize(workspace, runtime)
            else:
                from aka.light.tasks.content import identity,tree
                actual=identity(tree(workspace,include_ignored=True,allow_empty=True))
                expected={identity(declared_files)}
                if runtime and target["backend"] != "remote":
                    expected.add(identity({**declared_files, **runtime}))
                if actual not in expected:
                    raise ValueError('Frozen execution input changed')
                if runtime and target["backend"] != "remote" and actual == identity(declared_files):
                    materialize(workspace, runtime)
        else:
            declared_files = decode_files(request["files"])
            materialize(workspace, declared_files)
            if runtime and target["backend"] != "remote":
                materialize(workspace, runtime)
        environment = dict(request.get("environment", {}))
        if runtime is not None:
            if target["backend"] == "remote":
                declared_files.update(runtime)
            defaults = os.environ if target["backend"] == "local" else target.get("config", {}).get("environment", {})
            path = environment.get("PYTHONPATH", defaults.get("PYTHONPATH", ""))
            environment["PYTHONPATH"] = ":".join(filter(None, (request["runtime_path"], path)))
        factory = TaskExecutor
        if target["backend"] == "remote":
            from .remote import Executor
            factory = Executor
        elif target["backend"] not in {"local", "agate"}:
            entries = list(entry_points(group="aka.task_executors", name=target["backend"]))
            if len(entries) != 1:
                raise ValueError("Expected one installed executor for " + target["backend"])
            factory = entries[0].load()
        executor = factory(target=target, directory=directory, execution_id=evaluation_id,
                           previous_job=previous_job, on_job=on_job, control=control)
        if target['backend']=='remote':
            executor.launch_mode=request.get('launch_mode')
            # Explicit research inputs may live under cache/report paths which
            # normal source discovery deliberately ignores. Transfer precisely
            # the declared frozen input map, without adding live runtime files.
            executor.declared_input_files = declared_files
        validate_executor(executor)
        result = executor.reconcile_unrecorded() if recover_unrecorded else None
        if result is None:
            result = executor.run(CommandSpec(workspace=workspace, command=tuple(request["argv"]),
                timeout=target.get("timeout_s", 600), environment=environment,
                hardware=target.get("gpu", ""), outputs=tuple(request.get("outputs", []))))
        if "receipt" in result.details:
            return ExecutionReceipt(**result.details["receipt"])
        return ExecutionReceipt("completed" if result.transport_returncode == 0 and result.exit_code == 0 else "failed",
            {"stdout": result.stdout, "stderr": result.stderr, "exit_code": result.exit_code},
            result.resource.identifier or "" if result.resource else "")
    if target["backend"] == "local":
        if plan.kind != "local":
            raise ValueError("Local execution requires a local plan")
        materialize(directory, decode_files(request["files"]))
        process = subprocess.Popen(request["argv"], cwd=directory, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, start_new_session=True,
            env={**os.environ, **request.get("environment", {})})
        deadline = time.monotonic() + target.get("timeout_s", 600)
        while True:
            cancelled = control() == "cancel"
            timed_out = time.monotonic() >= deadline
            if cancelled or timed_out:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = process.communicate()
                return ExecutionReceipt("cancelled" if cancelled else "failed",
                    {"stdout": stdout, "stderr": stderr, "exit_code": process.returncode,
                     "reason": "Local command cancelled" if cancelled else "Local command timed out"})
            try:
                stdout, stderr = process.communicate(timeout=max(0, min(0.2, deadline - time.monotonic())))
                return ExecutionReceipt("completed" if process.returncode == 0 else "failed",
                    {"stdout": stdout, "stderr": stderr, "exit_code": process.returncode})
            except subprocess.TimeoutExpired:
                continue
    if target["backend"] != "agate":
        raise ValueError("Native vendor plans require the Agate backend")
    client = gateway_client(target)
    request_timeout = max(60.0, float(target.get("timeout_s", 600)))
    if not previous_job:
        submit_deadline = time.monotonic() + min(request_timeout, 120.0)
        request["idempotency_key"] = evaluation_id
        request["spec"] = {**request.get("spec", {}), "target_hardware": [target["gpu"]],
                           "num_gpus": target.get("num_gpus", 1)}
        request["timeout_s"] = target.get("timeout_s", 600)
        from aka.light.evaluation.source_transport import uploaded_request
        def upload(url, data):
            import tempfile
            with tempfile.NamedTemporaryFile() as stream:
                stream.write(data)
                stream.flush()
                _call_with_retry(lambda: client.upload_file(url, stream.name),
                                 control=control, deadline=submit_deadline)
        try:
            request = uploaded_request(request, evaluation_id, kind=plan.kind, state_directory=directory,
                json_call=lambda method, path, body, timeout: _call_with_retry(
                    lambda: client.prepare_uploads(
                        target["gpu"], body["files"], kind=plan.kind, num_gpus=target.get("num_gpus", 1)),
                    control=control, deadline=submit_deadline),
                upload=upload)
        except Exception as error:
            if not _is_transient_gateway_error(error):
                raise
            if control() == "cancel":
                return ExecutionReceipt("cancelled", {"reason": "Stopped during upload before execution admission"})
            return ExecutionReceipt("failed", {
                "submission_not_admitted": True,
                "error": {"code": "infra/upload_failed", "message": str(error)},
            })
        try:
            accepted = _call_with_retry(lambda: client.submit_job(plan.kind, request),
                                        control=control, deadline=submit_deadline)
        except Exception as error:
            from atrex_gateway_client.errors import GatewayError
            if not isinstance(error, GatewayError) or error.status not in {400, 422}:
                raise
            # A rejected declaration did not create a remote execution. Keep the
            # diagnostic as a failed receipt; only ambiguous writes need recovery.
            return ExecutionReceipt("failed", {"error": {
                "code": "validation/" + (error.reason or "request_rejected"),
                "message": str(error), "details": error.details}, "response": error.payload})
        previous_job = accepted["job_id"]
        on_job(previous_job)
    cancelled = False
    poll_errors = 0
    while True:
        if control() == "cancel" and not cancelled:
            try:
                _call_with_retry(lambda: client.cancel_job(previous_job),
                                 control=lambda: "run", deadline=time.monotonic() + 30.0, max_retries=3)
            except Exception as error:
                if not _is_transient_gateway_error(error):
                    raise
            cancelled = True
        # Short status reads survive proxies that time out held long-poll responses.
        try:
            raw = client.get_job(previous_job, wait=False)
            poll_errors = 0
        except Exception as error:
            if not _is_transient_gateway_error(error) or poll_errors >= 10:
                raise
            delay = _retry_delay(error, poll_errors, base_delay=1.0, max_delay=15.0)
            poll_errors += 1
            time.sleep(delay)
            continue
        state = raw.get("status")
        if state not in {"succeeded", "failed", "cancelled", "canceled", "timeout"}:
            time.sleep(3)
            continue
        if state in {"cancelled", "canceled"}:
            status = "cancelled"
        elif state != "succeeded":
            status = "failed"
        elif plan.kind == "dev":
            result = raw.get("result") or {}
            command_ok = raw.get("command_ok")
            if command_ok is None:
                command_ok = type(result.get("exit_code")) is int and result["exit_code"] == 0
            status = "completed" if command_ok is True else "failed"
        else:
            status = "completed"
        return ExecutionReceipt(status, raw, previous_job)

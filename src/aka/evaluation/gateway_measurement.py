"""Measurement policy for the retained typed/dev CLI adapter.

Execution supplies raw typed receipts in planned batch order. This adapter owns
shape slicing, latency aggregation and privacy, and never submits jobs or writes records.
The legacy CLI input inference remains a separate compatibility boundary.
"""
from pathlib import Path
from typing import Any

from .transport_results import (
    _shape_batch_reference,
    _optimizer_result_from_eval, _merge_optimizer_results, _hydrate_result_lines,
    _public_numerical_result_line, _hydrate_abba_result_lines,
    TEST_RESULT_PREFIX, ABBA_RESULT_PREFIX, NUMERICAL_RESULT_PREFIX,
)
from aka.contracts.evaluation import (
    DEFAULT_PERFORMANCE_TIMEOUT,
    MAX_TYPED_GATEWAY_JOB_TIMEOUT,
)
from .shapes import (
    request_shape_ids,
    batch_shape_ids,
    effective_shape_batch_size,
    shape_batch_request,
    shape_request_timeout,
)


class GatewayMeasurement:
    def __init__(self, request, *, workspace, hardware, private, batch_size, profiling=False, baseline=None, auto_coalesce=True):
        if not profiling:
            from .measurement_policy import agate_managed_clocks
            request = agate_managed_clocks(request)
        self.baseline = baseline
        self.request = request
        self.workspace = workspace
        self.hardware = hardware
        self.private = private
        self.profiling = profiling
        self.shape_ids = request_shape_ids(request)
        raw_timeout = (request.get("options") or {}).get("timeout_s")
        self._base_timeout = raw_timeout if type(raw_timeout) is int and raw_timeout > 0 else None
        raw_perf = (request.get("runner_overrides") or {}).get("perf_timeout_s")
        if isinstance(raw_perf, (int, float)) and not isinstance(raw_perf, bool) and raw_perf > 0:
            import math
            self._perf_timeout = math.ceil(raw_perf)
        else:
            self._perf_timeout = DEFAULT_PERFORMANCE_TIMEOUT
        self._is_abba = bool(request.get("abba"))
        effective_batch = batch_size
        if (
            not profiling
            and self._base_timeout is not None
            and self._base_timeout <= MAX_TYPED_GATEWAY_JOB_TIMEOUT
        ):
            requested_batch = (
                len(self.shape_ids)
                if auto_coalesce and self.uses_auto_sharding and self.shape_ids
                else batch_size
            )
            effective_batch = effective_shape_batch_size(
                self._base_timeout,
                requested_batch,
                0,
                performance_timeout=self._perf_timeout,
            )
        self.batches = ([self.shape_ids] if profiling
                        else batch_shape_ids(self.shape_ids, effective_batch))

    @property
    def uses_auto_sharding(self) -> bool:
        """True when ordinary Evaluate delegates multi-GPU sharding to Agate."""
        if self.profiling or self._is_abba:
            return False
        options = self.request.get("options") or {}
        shape_shards = options.get("shape_shards")
        if shape_shards is None:
            return True
        return type(shape_shards) is int and shape_shards > 1

    def request_for(self, index):
        if self.profiling:
            return self.request
        batch = self.batches[index]
        timeout_s = None
        if self._base_timeout is not None and len(batch) > 1:
            timeout_s = min(
                MAX_TYPED_GATEWAY_JOB_TIMEOUT,
                shape_request_timeout(
                    self._base_timeout,
                    len(batch),
                    performance_timeout=self._perf_timeout,
                ),
            )
        return shape_batch_request(
            self.request,
            batch,
            timeout_s=timeout_s,
            shape_shards=1 if self._is_abba else None,
        )

    def reference_content(self, index):
        return _shape_batch_reference(self.request_for(index)["reference"])

    def interpret(self, jobs):
        if len(jobs) != len(self.batches):
            raise ValueError("measurement requires one receipt per planned batch")
        metadata = self.request["reference"].get("metadata")
        performance = self.request.get("mode") != "correctness_only"
        results = [_optimizer_result_from_eval(job["result"], shapes, metadata,
            require_performance=performance, hardware=self.hardware,
            finalize_performance=len(self.batches) == 1)
            for job, shapes in zip(jobs, self.batches)]
        from .feedback import evaluation_feedback, merge_feedback
        results = [{**result, **evaluation_feedback(job["result"], shapes)}
            for result, job, shapes in zip(results, jobs, self.batches)]
        result = (_merge_optimizer_results(results, self.shape_ids, metadata,
            require_performance=performance, hardware=self.hardware)
            if len(results) > 1 else results[0])
        if len(results) > 1:
            result.update(merge_feedback(results))
        result = _mask_generalized_result(self.workspace, result, private=self.private, baseline=self.baseline)
        return result


def prepare_profile_output(stdout, *, private, failed):
    """Preserve public startup failures without publishing hidden candidate stdout."""
    if not private:
        return stdout
    import re
    # Portable Profile has no numerical RESULT_JSON contract. Its files and
    # stderr remain execution outputs; arbitrary stdout can contain private inputs.
    pattern = r"[^\s:]+: can't open file '[^'\n]+': \[Errno 2\] No such file or directory"
    return "\n".join(line for line in stdout.splitlines()
        if failed and len(line) <= 4096 and re.fullmatch(pattern, line))


def prepare_dev_output(workspace, stdout, *, evaluator, private, baseline=None):
    if evaluator:
        stdout = _hydrate_abba_result_lines(workspace, stdout, baseline=baseline)
        stdout = _hydrate_result_lines(workspace, stdout, baseline=baseline)
    if private:
        stdout = "\n".join(
            _public_numerical_result_line(line) if line.startswith(NUMERICAL_RESULT_PREFIX) else line
            for line in stdout.splitlines()
            if line.startswith((TEST_RESULT_PREFIX, ABBA_RESULT_PREFIX, NUMERICAL_RESULT_PREFIX)))
    return stdout


def _mask_generalized_result(
    workspace: Path, result: dict[str, Any], *, private: bool, baseline=None
) -> dict[str, Any]:
    """Hide exact inputs and failures but retain real latency keyed by opaque shape id."""
    if not private:
        return result
    masked = dict(result)
    if result.get("failures"):
        evaluation_failure = result.get("evaluation_failure")
        if isinstance(evaluation_failure, dict):
            masked["failures"] = [
                str(evaluation_failure.get("message") or "evaluation unavailable")
            ]
        elif result.get("actionable_diagnostics"):
            masked["failures"] = [
                "candidate compile/import/runtime failure; see actionable_diagnostics"
            ]
        else:
            masked["failures"] = [
                "one or more hidden evaluator cases failed; reproduce within the public shape_domain"
            ]
    masked["hidden_case_details"] = "shape inputs and failure details withheld"
    return masked



def with_measurement_conditions(stdout, *, gateway_warmup_iters):
    """Attach the selected warmup condition to each public measurement receipt."""
    import json
    lines = stdout.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith(TEST_RESULT_PREFIX):
            payload = json.loads(line[len(TEST_RESULT_PREFIX):])
            if isinstance(payload, dict):
                payload.setdefault("measurement_conditions", {})["gateway_warmup_iters"] = gateway_warmup_iters
                lines[index] = TEST_RESULT_PREFIX + json.dumps(payload) + "\n"
    return "".join(lines)

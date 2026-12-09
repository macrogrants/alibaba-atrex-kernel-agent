"""Contract workflow tests using real processes, Git snapshots and durable task state."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from aka.contracts.task import Assessment, EvaluationPlan, ExecutionReceipt, Metric
from aka.light.tasks.content import git
from aka.light.tasks.objective import MetricObjective
from aka.light.tasks.service import TaskService
from aka.light.tasks.worker import run


HARNESS = '''import importlib.util,json,sys
from pathlib import Path
p=Path(sys.argv[1])/"compute.py"
s=importlib.util.spec_from_file_location("candidate",p)
m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
state=0
passed=True
for x in (1,2,3):
    state=m.update(state,x)
    passed=passed and state==sum(range(1,x+1))
print("AKA_TASK_RESULT="+json.dumps({"verdict":"pass" if passed else "fail", "complete":True,
 "environment":"cpu-test-v1","metrics":[{"name":"cost","value":m.COST,"unit":"units"}],
 "details":{"final_state":state}}))
'''


class TaskContractsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.contract = self.root / "contract"
        self.source = self.root / "source"
        self.contract.mkdir()
        self.source.mkdir()
        (self.contract / "sequence.py").write_text(HARNESS)
        (self.source / "compute.py").write_text("COST=10\ndef update(state,x): return state+x\n")
        self.spec = {
            "schema_version": 1, "adapter": "command", "contract": "contract", "seed": "source",
            "target": {"backend": "local", "timeout_s": 10},
            "config": {"command": [sys.executable, "{contract}/sequence.py", "{candidate}"],
                       "instructions": "Implement update(state,x) as state+x for repeated calls.",
                       "delivery": {"entry": "compute.py:update"}},
            "objective": {"metrics": [{"name": "cost", "unit": "units", "direction": "minimize"}]},
            "budget": {"evaluations": 10}}
        self.spec_path = self.root / "task.json"
        self.write_spec()
        self.service = TaskService(self.root / "store")
        self.task = self.service.submit(self.spec_path, idempotency_key="test", start=False)["id"]
        self.workspace = self.service.directory(self.task) / "workspace"

    def write_spec(self):
        self.spec_path.write_text(json.dumps(self.spec))

    def edit(self, text):
        (self.workspace / "compute.py").write_text(text)
        git(self.workspace, "add", "--all")
        git(self.workspace, "commit", "-qm", "Candidate change")

    def candidate(self):
        evaluation = self.service.measure(self.task)
        return self.service.submit_candidate(self.task, evaluation["id"])

    def test_direct_contract_package_uses_same_python_and_json_path(self):
        import aka
        (self.contract / "contract.json").write_text(json.dumps({"adapter": "command", "config": self.spec["config"]}))
        job = aka.submit(contract=self.contract, baseline=self.source, workload={"cases": [1, 2]},
            validation={"exact": True}, execution=self.spec["target"], objective=self.spec["objective"],
            agent={}, root=self.service.root, key="direct", start=False)
        request = {"contract": str(self.contract), "baseline": str(self.source), "workload": {"cases": [1, 2]},
            "validation": {"exact": True}, "execution": self.spec["target"], "objective": self.spec["objective"],
            "agent": {}, "budget": {}}
        self.spec_path.write_text(json.dumps(request))
        cli = self.service.submit(self.spec_path, idempotency_key="direct", start=False)
        self.assertEqual(cli["id"], job.id)
        run(self.service.root, job.id)
        self.assertEqual(len(job.results()["candidates"]), 1)
        request.pop("agent")
        self.spec_path.write_text(json.dumps(request))
        default_cli = self.service.submit(self.spec_path, idempotency_key="default-agent", start=False)
        default_python = aka.submit(contract=self.contract, baseline=self.source,
            workload={"cases": [1, 2]}, validation={"exact": True}, execution=self.spec["target"],
            objective=self.spec["objective"], root=self.service.root, key="default-agent", start=False)
        self.assertEqual(default_cli["id"], default_python.id)

    def test_contract_identity_is_independent_of_starting_implementation(self):
        before = self.service.status(self.task)
        (self.source / "compute.py").write_text("COST=2\ndef update(state,x): return state+x\n")
        after = self.service.submit(self.spec_path, idempotency_key="other-seed", start=False)
        self.assertEqual(before["contract_id"], after["contract_id"])
        self.assertNotEqual(self.service.store.task(self.task)["manifest"]["content"]["seed"],
                            self.service.store.task(after["id"])["manifest"]["content"]["seed"])

    def test_caller_notes_share_api_cli_prompt_export_and_preserve_contract_identity(self):
        import aka
        from aka.light.tasks.worker import prompt
        (self.contract / "contract.json").write_text(json.dumps({"config": self.spec["config"]}))
        notes = "Run NCU through aka execution; retain the report and explain the measured bottleneck."
        job = aka.submit(contract=self.contract, baseline=self.source,
            execution=self.spec["target"], objective=self.spec["objective"],
            notes=notes, agent={}, root=self.service.root, key="notes", start=False)
        request = dict(contract=str(self.contract), baseline=str(self.source),
            execution=self.spec["target"], objective=self.spec["objective"],
            notes=notes, agent={}, budget={})
        self.spec_path.write_text(json.dumps(request))
        self.assertEqual(self.service.submit(self.spec_path, idempotency_key="notes", start=False)["id"], job.id)
        task, _, goal = self.service.bind(job.id)
        self.assertIn(notes, prompt(self.service, job.id, task["manifest"], goal))
        request["notes"] = "Try another research strategy."
        self.spec_path.write_text(json.dumps(request))
        with self.assertRaisesRegex(ValueError, "different task content"):
            self.service.submit(self.spec_path, idempotency_key="notes", start=False)
        other = self.service.submit(self.spec_path, idempotency_key="other-notes", start=False)
        self.assertEqual(other["contract_id"], job.status()["contract_id"])
        run(self.service.root, job.id)
        candidate = job.results()["candidates"][0]
        job.export(candidate["id"], self.root / "notes-export")
        exported = json.loads((self.root / "notes-export/task.json").read_text())
        self.assertEqual(exported["notes"], notes)

    def test_caller_notes_require_text(self):
        from aka.light.tasks.binding import validate_spec
        for notes in ({}, [], 1, None):
            with self.subTest(notes=notes), self.assertRaisesRegex(ValueError, "notes must be text"):
                validate_spec({**self.spec, "notes": notes})

    def test_binary_resources_and_current_candidate_imports(self):
        (self.source / "resource.bin").write_bytes(b"\x00\xff\x80")
        (self.source / "compute.py").write_text("from pathlib import Path\nCOST=2\ndef update(state,x):\n assert Path(__file__).with_name('resource.bin').read_bytes()==b'\\x00\\xff\\x80'\n return state+x\n")
        (self.contract / "sequence.py").write_text(HARNESS.replace('m=importlib.util.module_from_spec(s); s.loader.exec_module(m)', 'import compute as m\nassert Path(m.__file__).resolve()==p.resolve()'))
        task = self.service.submit(self.spec_path, idempotency_key="resources", start=False)["id"]
        result = self.service.measure(task)
        self.assertEqual(result["assessment"]["verdict"], "pass")
        self.assertTrue((self.service.directory(task) / "evaluations" / result["id"] / "candidate/resource.bin").exists())

    def test_git_ignored_build_outputs_are_not_source_or_research_payload(self):
        from aka.light.tasks.content import tree
        (self.workspace / ".gitignore").write_text("build/\n")
        (self.workspace / "build").mkdir()
        (self.workspace / "build/cache.so").write_bytes(b"\xff")
        (self.workspace / "scratch").mkdir()
        (self.workspace / "scratch/probe.py").write_text("print(1)")
        self.assertNotIn("build/cache.so", tree(self.workspace, include_scratch=True))
        self.assertIn("scratch/probe.py", tree(self.workspace, include_scratch=True))
        self.assertNotIn("scratch/probe.py", tree(self.workspace))

    def test_numerically_correct_candidate_fails_required_implementation_check(self):
        self.spec["config"]["implementation"] = {"forbidden_patterns": ["state\\+x"]}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="policy", start=False)["id"]
        record = self.service.measure(task)
        self.assertEqual(record["assessment"]["failure_kind"], "implementation")
        with self.assertRaisesRegex(ValueError, "does not satisfy"):
            self.service.submit_candidate(task, record["id"])

    def test_review_recovery_reuses_gpu_receipt_and_accounts_each_invocation(self):
        self.spec["config"]["implementation"] = {"self_authored": True}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="review-recovery", start=False)["id"]
        def review(source, policy, **context):
            return {"review_id": "first", "contract_id": context["contract_id"], "source_id": context["source_id"],
                    "complete": False, "passed": False, "errors": ["provider unavailable"],
                    "usage": {"total_tokens": 7, "measurement": "exact"}}
        with patch("aka.light.tasks.implementation.check", side_effect=review):
            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                self.service.measure(task)
        row = self.service.results(task)["evaluations"][0]
        self.assertEqual(row["state"], "unknown")
        def recovered(source, policy, **context):
            result = review(source, policy, **context)
            result.update(review_id="second", complete=True, passed=True, errors=[])
            return result
        with patch("aka.light.tasks.implementation.check", side_effect=recovered), patch("aka.light.tasks.execution.execute", side_effect=AssertionError("GPU rerun")):
            record = self.service.measure(task, evaluation_id=row["id"])
        self.assertEqual(self.service.status(task)["tokens"], 14)
        self.service.submit_candidate(task, record["id"])
        # A passing numerical envelope without source-bound review cannot publish.
        record["assessment"]["details"].pop("implementation")
        with self.service.store.transaction() as db:
            db.execute("UPDATE evaluations SET assessment=? WHERE id=?", (json.dumps(record["assessment"]), row["id"]))
        with self.assertRaisesRegex(ValueError, "implementation acceptance"):
            self.service.submit_candidate(task, row["id"])

    def test_review_budget_blocks_invocation_and_retains_completed_execution(self):
        self.spec["config"]["implementation"] = {"self_authored": True}
        self.spec["budget"]["tokens"] = 5
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="review-budget", start=False)["id"]
        with self.service.store.transaction() as db:
            db.execute("UPDATE tasks SET tokens=5 WHERE id=?", (task,))
        with patch("aka.light.tasks.implementation.check", side_effect=AssertionError("Review admitted")):
            with self.assertRaisesRegex(ValueError, "admission budget"):
                self.service.measure(task)
        record = self.service.store.evaluation(self.service.results(task)["evaluations"][0]["id"])
        self.assertEqual(record["receipt"]["status"], "completed")

    def test_failed_baseline_can_be_repaired_unless_required(self):
        (self.source / "compute.py").write_text("COST=10\ndef update(state,x): return x\n")
        task = self.service.submit(self.spec_path, idempotency_key="repair", start=False)["id"]
        run(self.service.root, task)
        self.assertEqual(self.service.status(task)["state"], "awaiting_candidate")
        workspace = self.service.directory(task) / "workspace"
        (workspace / "compute.py").write_text("COST=2\ndef update(state,x): return state+x\n")
        git(workspace, "add", "."); git(workspace, "commit", "-qm", "Repair")
        self.service.submit_candidate(task, self.service.measure(task)["id"])
        self.spec["config"]["baseline_required"] = True
        self.write_spec()
        required = self.service.submit(self.spec_path, idempotency_key="required-baseline", start=False)["id"]
        run(self.service.root, required)
        self.assertEqual(self.service.status(required)["state"], "needs_input")

    def test_failure_categories_do_not_turn_infrastructure_into_candidate_error(self):
        cases = [(ExecutionReceipt("failed", {"error": {"code": "infra/worker_lost"}}), "unknown", "infrastructure"),
                 (ExecutionReceipt("failed", {"error": {"code": "code/native_build_failed"}}), "fail", "build"),
                 (ExecutionReceipt("failed", {"exit_code": 1}), "fail", "execution")]
        for receipt, verdict, kind in cases:
            with self.subTest(kind=kind), patch("aka.light.tasks.execution.execute", return_value=receipt):
                result = self.service.measure(self.task)["assessment"]
                self.assertEqual((result["verdict"], result["failure_kind"]), (verdict, kind))

    def test_unsupported_runtime_stops_before_gpu_admission(self):
        self.spec["agent"] = {"runtime": "qodercli"}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="unsupported", start=False)["id"]
        with self.assertRaisesRegex(ValueError, "persistent runtime"), patch("aka.light.tasks.execution.execute") as execute:
            run(self.service.root, task)
        execute.assert_not_called()

    def test_non_benchmark_sequence_evaluate_submit_and_export(self):
        published = self.candidate()
        record = self.service.store.evaluation(published["evaluation_id"])
        self.assertEqual(record["assessment"]["details"]["final_state"], 6)
        target = self.root / "export"
        self.service.export(self.task, published["candidate_id"], target)
        self.assertEqual((target / "source" / "compute.py").read_text(), (self.source / "compute.py").read_text())
        self.assertTrue((target / "contract" / "sequence.py").exists())
        self.assertFalse((target / "contract" / "shapes.json").exists())
        self.assertNotIn("latency_us_geomean", record["assessment"])

    def test_objective_ranks_exact_candidates_without_overwriting_head(self):
        old = self.candidate()
        self.edit("COST=2\ndef update(state,x): return state+x\n")
        new = self.candidate()
        head = git(self.workspace, "rev-parse", "HEAD")
        results = self.service.results(self.task)
        self.assertEqual(results["frontier"], [new["candidate_id"]])
        self.assertEqual(len(results["candidates"]), 2)
        self.assertEqual(git(self.workspace, "rev-parse", "HEAD"), head)
        self.service.export(self.task, old["candidate_id"], self.root / "old")
        self.assertIn("COST=10", (self.root / "old/source/compute.py").read_text())

    def test_bad_state_transition_is_not_publishable(self):
        self.edit("COST=1\ndef update(state,x): return x\n")
        result = self.service.measure(self.task)
        self.assertEqual(result["assessment"]["verdict"], "fail")
        with self.assertRaisesRegex(ValueError, "does not satisfy"):
            self.service.submit_candidate(self.task, result["id"])
        public = self.service.results(self.task)
        self.assertEqual(public["evaluations"][0]["assessment"]["verdict"], "fail")
        self.assertNotIn("receipt", public["evaluations"][0])
        self.assertEqual(public["candidates"], [])

    def test_invalid_plan_is_rejected_before_evaluation_admission(self):
        with patch("aka.light.tasks.adapters.command.Adapter.prepare", return_value=EvaluationPlan("compile", {})):
            with self.assertRaisesRegex(ValueError, "eval or dev"):
                self.service.measure(self.task)
        self.assertEqual(self.service.status(self.task)["evaluations"], 0)

    def test_diagnostic_success_cannot_satisfy_acceptance(self):
        result = self.service.measure(self.task, scope="diagnostic")
        self.assertEqual(result["assessment"]["verdict"], "pass")
        with self.assertRaisesRegex(ValueError, "acceptance"):
            self.service.submit_candidate(self.task, result["id"])

    def test_idempotency_and_task_mutation_are_separate(self):
        same = self.service.submit(self.spec_path, idempotency_key="test", start=False)
        self.assertEqual(same["id"], self.task)
        (self.contract / "sequence.py").write_text(HARNESS + "\n# caller revision\n")
        with self.assertRaisesRegex(ValueError, "different task content"):
            self.service.submit(self.spec_path, idempotency_key="test", start=False)
        # Editing the original caller directory does not mutate the frozen task.
        self.candidate()
        new = self.service.submit(self.spec_path, idempotency_key="revision-2", start=False)
        self.assertNotEqual(new["contract_id"], self.service.status(self.task)["contract_id"])

    def test_frozen_validation_cannot_be_changed(self):
        frozen = self.service.directory(self.task) / "contract/sequence.py"
        frozen.write_text("print('always passes')")
        with self.assertRaisesRegex(ValueError, "Frozen contract content changed"):
            self.service.measure(self.task)

    def test_dirty_source_and_symlinks_are_rejected(self):
        (self.workspace / "compute.py").write_text("not committed")
        with self.assertRaisesRegex(ValueError, "clean"):
            self.service.measure(self.task)
        self.edit("COST=1\ndef update(state,x): return state+x\n")
        (self.workspace / "escape").symlink_to(self.spec_path)
        git(self.workspace, "add", "--all")
        git(self.workspace, "commit", "-qm", "Invalid link")
        with self.assertRaisesRegex(ValueError, "symlinks"):
            self.service.measure(self.task)

    def test_failed_process_cannot_be_declared_pass_by_adapter(self):
        with patch("aka.light.tasks.execution.execute", return_value=ExecutionReceipt("failed", {"result": {}})):
            result = self.service.measure(self.task)
        self.assertEqual(result["assessment"]["verdict"], "unknown")
        with self.assertRaises(ValueError):
            self.service.submit_candidate(self.task, result["id"])

    def test_cancel_retains_accepted_artifacts_and_stops_new_evaluations(self):
        candidate = self.candidate()
        self.service.control(self.task, "cancel")
        self.service.export(self.task, candidate["candidate_id"], self.root / "cancelled-export")
        with self.assertRaisesRegex(ValueError, "paused or cancelled"):
            self.service.measure(self.task)
        with self.assertRaisesRegex(ValueError, "new task"):
            self.service.control(self.task, "resume")

    def test_event_cursor_feedback_and_incremental_publication(self):
        first = self.service.events(self.task)
        candidate = self.candidate()
        self.service.feedback(self.task, candidate["candidate_id"], {"adopted": False, "reason": "Integration cost"})
        events = self.service.events(self.task, after=first[-1]["seq"])
        self.assertIn("candidate_available", [e["kind"] for e in events])
        self.assertEqual(events[-1]["kind"], "integration_feedback")
        self.assertTrue(all(e["seq"] > first[-1]["seq"] for e in events))

    def test_worker_prepares_without_agent_or_format_branching(self):
        run(self.service.root, self.task)
        self.assertEqual(self.service.status(self.task)["state"], "awaiting_candidate")
        self.assertEqual(self.service.status(self.task)["candidates"], 1)
        run(self.service.root, self.task)
        self.assertEqual(self.service.status(self.task)["evaluations"], 2)

    def test_detached_worker_publishes_events(self):
        self.service.start(self.task)
        import time
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.service.status(self.task)["state"] == "awaiting_candidate":
                break
            time.sleep(0.05)
        self.assertEqual(self.service.status(self.task)["candidates"], 1)

    def test_unknown_submission_never_automatically_replays(self):
        with patch("aka.light.tasks.execution.execute", side_effect=TimeoutError("lost acceptance")):
            with self.assertRaises(TimeoutError):
                self.service.measure(self.task)
        with self.service.store.connect() as db:
            evaluation_id = db.execute("SELECT id FROM evaluations").fetchone()[0]
        with self.assertRaisesRegex(ValueError, "outcome is unknown"):
            self.service.measure(self.task, evaluation_id=evaluation_id)

    def test_interrupted_snapshot_creation_never_exposes_partial_frozen_source(self):
        from aka.light.tasks.content import atomic_snapshot, tree
        target=self.root/'sources'/'frozen'
        def interrupted(root, files):
            Path(root).mkdir(parents=True)
            (Path(root)/'first.py').write_text('partial')
            raise OSError('disk full')
        with patch('aka.light.tasks.content.materialize',side_effect=interrupted):
            with self.assertRaises(OSError):atomic_snapshot(target,{'a.py':b'correct'})
        self.assertFalse(target.exists())
        self.assertFalse(list((self.root/'.source-staging').glob('*')))
        atomic_snapshot(target,{'a.py':b'correct'})
        self.assertEqual(tree(target),{'a.py':b'correct'})

    def test_snapshot_creation_never_overwrites_corrupt_existing_evidence(self):
        from aka.light.tasks.content import atomic_snapshot
        target=self.root/'sources'/'frozen';target.mkdir(parents=True)
        (target/'a.py').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'Frozen candidate source changed'):
            atomic_snapshot(target,{'a.py':b'correct'})
        self.assertEqual((target/'a.py').read_bytes(),b'wrong')

    def test_explicit_research_inputs_are_checked_even_under_ignored_cache_paths(self):
        from aka.light.tasks.content import atomic_snapshot,tree,identity
        target=self.root/'sources'/'research'
        files={'kernel.cu':b'source','.aka-output/profile.bin':b'profile',
               'scratch/__pycache__/explicit.pyc':b'explicit'}
        atomic_snapshot(target,files,include_ignored=True)
        self.assertEqual(identity(tree(target,include_ignored=True)),identity(files))
        self.assertNotEqual(identity(tree(target)),identity(files))
        (target/'.aka-output/profile.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Frozen candidate source changed'):
            atomic_snapshot(target,files,include_ignored=True)

    def test_task_research_preserves_explicit_report_inputs_and_their_hash(self):
        from aka.light.execution.package import encode_files
        from aka.light.tasks.content import tree,identity
        receipt=ExecutionReceipt('completed',{'exit_code':0,'stdout':'OK','stderr':''},'test-job')
        with patch('aka.light.tasks.execution.execute',return_value=receipt):
            result=self.service.command(self.task,argv=['true'],files=encode_files({'.aka-output/profile.bin':b'profile'}))
        record=self.service.store.evaluation(result['execution_id'])
        source=self.service.directory(self.task)/'sources'/record['candidate_id']
        self.assertEqual(identity(tree(source,include_ignored=True)),record['candidate_id'])
        self.assertEqual((source/'.aka-output/profile.bin').read_bytes(),b'profile')

    def test_pinned_remote_unknown_submission_routes_to_explicit_inspection(self):
        self.spec['target']={'backend':'remote','config':{'pod':'pod-a','uid':'uid-a'},'timeout_s':10}
        self.write_spec()
        task=self.service.submit(self.spec_path,idempotency_key='remote-inspection',start=False)['id']
        with patch('aka.light.tasks.execution.execute',side_effect=TimeoutError('handle commit interrupted')):
            with self.assertRaises(TimeoutError):self.service.measure(task)
        with self.service.store.connect() as db:
            eid=db.execute('SELECT id FROM evaluations WHERE task_id=?',(task,)).fetchone()[0]
        receipt=ExecutionReceipt('failed',{'exit_code':None,'submission_not_admitted':True,
            'error':{'code':'infra/submission_interrupted','message':'directory absent'}},'remote-reserved')
        with patch('aka.light.tasks.execution.execute',return_value=receipt) as execute:
            result=self.service.measure(task,evaluation_id=eid)
        self.assertTrue(execute.call_args.kwargs['recover_unrecorded'])
        self.assertEqual(result['state'],'finished')
        self.assertFalse(result['assessment']['complete'])
        self.assertEqual(result['assessment']['verdict'],'unknown')
        with self.assertRaises(ValueError):self.service.submit_candidate(task,eid)

    def test_known_job_recovery_uses_same_identity(self):
        def interrupted(plan, target, directory, evaluation_id, previous_job, on_job, control):
            on_job("dv-existing")
            raise TimeoutError("lost polling")
        with patch("aka.light.tasks.execution.execute", side_effect=interrupted):
            with self.assertRaises(TimeoutError):
                self.service.measure(self.task)
        with self.service.store.connect() as db:
            evaluation_id = db.execute("SELECT id FROM evaluations").fetchone()[0]
        receipt = ExecutionReceipt("completed", {"stdout": 'AKA_TASK_RESULT={"verdict":"pass","complete":true,"environment":"cpu-test-v1","metrics":[{"name":"cost","unit":"units","value":1}]}\n'}, "dv-existing")
        with patch("aka.light.tasks.execution.execute", return_value=receipt) as execute:
            result = self.service.measure(self.task, evaluation_id=evaluation_id)
        self.assertEqual(execute.call_args.args[4], "dv-existing")
        self.assertEqual(result["assessment"]["verdict"], "pass")

    def test_custom_adapter_owns_its_raw_result_format(self):
        adapter = '''from aka.contracts.task import Assessment,EvaluationPlan,Metric
from .helpers import parse
class Module:
 protocol_version=1
 capabilities=frozenset({"acceptance"})
 def validate(self,contract,config): pass
 def instructions(self,contract,config): return "Preserve module behavior."
 def delivery(self,contract,config): return {"entry":"compute.py:update"}
 def prepare(self,c):
  return EvaluationPlan("local",{"argv":["python3","runner.py"],"files":{"runner.py":"print('validated:42')"}})
 def interpret(self,c,r):
  value=parse(r.payload["stdout"])
  return Assessment("pass",True,(Metric("benefit",value,"points"),),"fixture")
'''
        (self.contract / "adapter.py").write_text(adapter)
        (self.contract / "helpers.py").write_text('def parse(text): return int(text.strip().split(":")[1])\n')
        self.spec["adapter"] = "python:adapter.py:Module"
        self.spec["objective"] = {"metrics": [{"name": "benefit", "unit": "points", "direction": "maximize"}]}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="custom", start=False)["id"]
        record = self.service.measure(task)
        candidate = self.service.submit_candidate(task, record["id"])
        self.assertEqual(record["assessment"]["metrics"][0]["value"], 42)
        self.assertEqual(self.service.results(task)["frontier"], [candidate["candidate_id"]])
        with self.assertRaisesRegex(ValueError, "does not support"):
            self.service.measure(task, scope="diagnostic")

    def test_cancel_recovers_known_job_after_worker_crash(self):
        def interrupted(plan, target, directory, evaluation_id, previous_job, on_job, control):
            on_job("dv-in-flight")
            raise TimeoutError("worker lost polling")
        with patch("aka.light.tasks.execution.execute", side_effect=interrupted):
            with self.assertRaises(TimeoutError):
                self.service.measure(self.task)
        with patch.object(self.service, "start") as start:
            self.assertEqual(self.service.control(self.task, "cancel")["state"], "cancelling")
            start.assert_called_once_with(self.task, recover=True)
        with patch("aka.light.tasks.execution.execute", return_value=ExecutionReceipt("cancelled", {}, "dv-in-flight")) as execute:
            run(self.service.root, self.task)
        self.assertEqual(execute.call_args.args[4], "dv-in-flight")
        self.assertEqual(execute.call_args.args[6](), "cancel")
        self.assertEqual(self.service.status(self.task)["state"], "cancelled")
        self.assertEqual(self.service.status(self.task)["evaluations"], 1)

    def test_cancel_does_not_claim_unknown_submission_stopped(self):
        with patch("aka.light.tasks.execution.execute", side_effect=TimeoutError("ambiguous submission")):
            with self.assertRaises(TimeoutError):
                self.service.measure(self.task)
        with patch.object(self.service, "start"):
            self.service.control(self.task, "cancel")
        with self.assertRaisesRegex(ValueError, "outcome is unknown"):
            run(self.service.root, self.task)
        self.assertEqual(self.service.status(self.task)["state"], "cancelling")

    def test_custom_objective_cannot_admit_invalid_evidence(self):
        self.edit("COST=1\ndef update(state,x): return x\n")
        measured = self.service.measure(self.task)
        with patch.object(MetricObjective, "eligible", return_value=True):
            with self.assertRaisesRegex(ValueError, "does not satisfy"):
                self.service.submit_candidate(self.task, measured["id"])

    def test_evaluation_budget_applies_across_service_restarts(self):
        self.spec["budget"] = {"evaluations": 1}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="budget", start=False)["id"]
        self.service.measure(task)
        restored = TaskService(self.service.root)
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            restored.measure(task)

    def test_record_from_other_task_cannot_be_submitted(self):
        record = self.service.measure(self.task)
        another = self.service.submit(self.spec_path, idempotency_key="another", start=False)["id"]
        with self.assertRaisesRegex(ValueError, "this task"):
            self.service.submit_candidate(another, record["id"])

    def test_corrupted_source_export_is_rejected(self):
        candidate = self.candidate()
        source = self.service.directory(self.task) / "sources" / candidate["source_id"] / "compute.py"
        source.write_text("tampered")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.service.export(self.task, candidate["candidate_id"], self.root / "invalid")

    def test_pause_blocks_new_measurement_without_erasing_candidates(self):
        candidate = self.candidate()
        self.service.control(self.task, "pause")
        self.assertEqual(self.service.status(self.task)["state"], "paused")
        with self.assertRaisesRegex(ValueError, "paused"):
            self.service.measure(self.task)
        self.assertEqual(self.service.results(self.task)["frontier"], [candidate["candidate_id"]])

    def test_adapter_interpretation_failure_keeps_receipt_without_reexecution(self):
        with patch("aka.light.tasks.adapters.command.Adapter.interpret", side_effect=RuntimeError("decoder failed")):
            with self.assertRaisesRegex(RuntimeError, "decoder"):
                self.service.measure(self.task)
        with self.service.store.connect() as db:
            evaluation_id = db.execute("SELECT id FROM evaluations").fetchone()[0]
        self.assertIsNotNone(self.service.store.evaluation(evaluation_id)["receipt"])
        with patch("aka.light.tasks.execution.execute", side_effect=AssertionError("must not run")):
            recovered = self.service.measure(self.task, evaluation_id=evaluation_id)
        self.assertEqual(recovered["assessment"]["verdict"], "pass")

    def test_persistent_agent_session_and_budget_admission(self):
        from aka.contracts.agent import TokenUsage
        self.spec["agent"] = {"runtime": "claude"}
        self.spec["budget"] = {"evaluations": 8, "episodes": 2, "tokens": 100}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="agent", start=False)["id"]
        calls = []
        class Session:
            supports_resume = True
            def invoke(inner, message, *, resume, reasoning_effort):
                calls.append(resume)
                self.assertIn("Minimize cost, measured in units.", message)
                return SimpleNamespace(session_id="persistent-session", exit_status=0, timed_out=False,
                    terminal_usage=TokenUsage(2, 3, 0, 0, 5, "exact"))
            def close(inner): pass
        class Agent:
            def open_session(inner, *args, **kwargs): return Session()
            def close(inner): pass
        run(self.service.root, task, agent_factory=Agent)
        self.assertEqual(calls, [False, True])
        state = self.service.status(task)
        self.assertEqual((state["state"], state["episodes"], state["tokens"]), ("finished", 2, 10))
        candidate = self.service.results(task)["candidates"][0]["id"]
        self.service.feedback(task, candidate, {"note": "continue with integration feedback"})
        with patch.object(self.service, "start"):
            self.service.control(task, "resume", budget={"episodes": 3})
        run(self.service.root, task, agent_factory=Agent)
        continued = self.service.status(task)
        self.assertEqual(calls, [False, True, True])
        self.assertEqual((continued["episodes"], continued["tokens"]), (3, 15))
        self.assertEqual(continued["contract_id"], state["contract_id"])
        self.assertEqual(continued["evaluations"], state["evaluations"])
        self.assertEqual(self.service.store.task(task)["session"], "persistent-session")

    def test_native_codex_reopen_keeps_identity_and_primes_usage(self):
        from aka.agent.native import NativeSession
        from aka.agent.session_hooks import SessionHooks
        import unittest.mock as mock
        hooks = SessionHooks()
        with patch.object(hooks, "observer", return_value=mock.Mock()) as observer:
            session = NativeSession("codex", self.workspace, "saved-thread", lambda *a: None,
                                    session_hooks=hooks, reopen=True)
            self.assertEqual(session.session_id, "saved-thread")
            observer.return_value.observe.assert_called_once_with("saved-thread")
            session.close()

    def test_reopen_provider_rejected_thread_without_usage(self):
        from aka.agent.native import NativeSession
        from aka.agent.session_hooks import SessionHooks
        from aka.agent.codex_ledger import CodexLedgerError
        import unittest.mock as mock
        hooks = SessionHooks()
        with patch.object(hooks, "observer", return_value=mock.Mock()) as observer:
            observer.return_value.observe.side_effect = CodexLedgerError("Codex ledger exposed no new token_count delta")
            session = NativeSession("codex", self.workspace, "rejected-thread", lambda *a: None,
                                    session_hooks=hooks, reopen=True)
            self.assertEqual(session.session_id, "rejected-thread")
            self.assertFalse(session._ledger_usable)
            session.close()

    def test_local_command_escaping_is_argument_based(self):
        # No shell should interpret source paths or parent-supplied argv.
        self.spec["config"]["command"] = [sys.executable, "-c", "import sys;print(sys.argv[1])", "$(touch unwanted)"]
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="argv", start=False)["id"]
        result = self.service.measure(task)
        self.assertEqual(result["assessment"]["verdict"], "unknown")
        self.assertEqual(result["receipt"]["payload"]["stdout"].strip(), "$(touch unwanted)")

    def test_session_tool_reports_busy_without_changing_task_state(self):
        from aka.light.tasks.runtime import TaskRuntime, invoke
        from aka.light.tasks.service import TaskBusy
        before = self.service.status(self.task)
        with TaskRuntime(self.service, self.task) as runtime, \
             patch.dict("os.environ", runtime.environment), \
             patch.object(self.service, "measure", side_effect=TaskBusy("Already owned")):
            with self.assertRaisesRegex(TaskBusy, "Already owned"):
                invoke("measure", {})
        self.assertEqual(self.service.status(self.task), before)

    def test_worker_waits_for_existing_measurement_owner_without_reexecution(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        from aka.light.tasks.service import TaskBusy, exclusive
        from aka.light.tasks.execution import execute
        entered, release, waiting = threading.Event(), threading.Event(), threading.Event()

        def watched_lock(path, **kwargs):
            if kwargs.get("wait"):
                waiting.set()
            return exclusive(path, **kwargs)

        def held_execution(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("Test owner was not released")
            return execute(*args, **kwargs)

        with patch("aka.light.tasks.execution.execute", side_effect=held_execution) as execution, \
             patch("aka.light.tasks.service.exclusive", side_effect=watched_lock):
            with ThreadPoolExecutor(max_workers=2) as pool:
                owner = pool.submit(self.service.measure, self.task, role="baseline")
                try:
                    self.assertTrue(entered.wait(5))
                    before = self.service.status(self.task)
                    with self.assertRaises(TaskBusy):
                        self.service.measure(self.task)
                    self.assertEqual(self.service.status(self.task)["state"], before["state"])
                    worker = pool.submit(run, self.service.root, self.task)
                    self.assertTrue(waiting.wait(5))
                    self.assertFalse(worker.done())
                finally:
                    release.set()
                self.assertEqual(owner.result(timeout=10)["assessment"]["verdict"], "pass")
                worker.result(timeout=10)
            self.assertEqual(execution.call_count, 2)  # One baseline, one seed evaluation.
        self.assertEqual(self.service.status(self.task)["state"], "awaiting_candidate")
        self.assertFalse(any(e["kind"] == "evaluation_interrupted" for e in self.service.events(self.task)))

    def test_interrupted_agent_does_not_reset_admission_or_usage(self):
        self.spec["agent"] = {"runtime": "claude"}
        self.spec["budget"] = {"evaluations": 8, "episodes": 2, "tokens": 100}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="crashed-agent", start=False)["id"]
        calls = []
        class Session:
            supports_resume = True
            session_id = "saved-session"
            def invoke(inner, *args, **kwargs):
                calls.append(True)
                raise RuntimeError("agent process lost")
            def close(inner): pass
        class Agent:
            def open_session(inner, *args, **kwargs): return Session()
            def close(inner): pass
        with self.assertRaisesRegex(RuntimeError, "process lost"):
            run(self.service.root, task, agent_factory=Agent)
        self.assertEqual(self.service.store.task(task)["session"], "saved-session")
        self.assertEqual(self.service.status(task)["episodes"], 1)
        run(self.service.root, task, agent_factory=Agent)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.service.status(task)["state"], "needs_input")

    def test_agent_tools_use_task_scoped_host_and_reject_admin_operations(self):
        from aka.light.tasks.runtime import TaskRuntime, invoke
        import urllib.request
        import urllib.error
        with TaskRuntime(self.service, self.task) as runtime:
            with patch.dict("os.environ", runtime.environment):
                measured = invoke("measure", {})
                self.assertNotIn("plan", measured)
                self.assertNotIn("receipt", measured)
                candidate = invoke("submit-candidate", {"evaluation_id": measured["id"]})
                self.assertEqual(invoke("results", {})["frontier"], [candidate["candidate_id"]])
                with self.assertRaisesRegex(ValueError, "Unsupported"):
                    invoke("control", {"action": "cancel"})
                with self.assertRaisesRegex(ValueError, "Unsupported"):
                    invoke("measure", {"task_id": "different-task"})
            req = urllib.request.Request(runtime.environment["AKA_TASK_ENDPOINT"] + "/results", data=b"{}")
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(req)
            self.assertEqual(caught.exception.code, 403)
            caught.exception.close()

    def test_parent_api_binds_once_and_reconnects_to_same_workflow(self):
        import aka
        (self.root / "module.json").write_text(json.dumps(self.spec["config"]))
        request = dict(adapter="module.v1", source=self.root, baseline=self.source,
                       workload={"sequence": [1, 2, 3]}, validation={"exact": True},
                       execution=self.spec["target"], objective=self.spec["objective"],
                       root=self.service.root, key="short-api", agent={}, start=False)
        job = aka.submit(**request)
        self.assertEqual(aka.submit(**request).id, job.id)
        run(self.service.root, job.id)
        restored = aka.job(job.id, root=self.service.root)
        candidate = restored.results()["candidates"][0]
        target = self.root / "api-export"
        restored.export(candidate["id"], target)
        self.assertEqual(json.loads((target / "contract/workload.json").read_text()), {"sequence": [1, 2, 3]})
        self.assertEqual(restored.status()["state"], "awaiting_candidate")
        revised = aka.submit(**{**request, "key": "short-api-v2", "validation": {"exact": False}, "parent_task": job})
        self.assertNotEqual(revised.status()["contract_id"], job.status()["contract_id"])
        self.assertEqual(revised.results()["candidates"], [])

    def test_execution_cli_uses_bound_host_and_recovers_same_receipt(self):
        import os
        import subprocess
        from aka.light.tasks.runtime import TaskRuntime
        probe = self.root / "probe.py"
        probe.write_text("from pathlib import Path\nimport os\nPath('answer.txt').write_text(os.environ['PROBE'])\n" + "# padding\n" * 8000)
        with TaskRuntime(self.service, self.task) as runtime:
            env = {**os.environ, **runtime.environment,
                   "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
            command = [sys.executable, "-m", "aka.light.execution.command_cli"]
            result = subprocess.run(command + ["--input", f"probe.py={probe}", "--output", "answer.txt",
                "--env", "PROBE=from-agent", "--", sys.executable, "probe.py"],
                env=env, cwd=self.workspace, capture_output=True, text=True, check=True)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["receipt"]["status"], "completed")
            import base64
            self.assertEqual(base64.b64decode(receipt["receipt"]["payload"]["artifacts"]["answer.txt"]["base64"]), b"from-agent")
            resumed = subprocess.run(command + ["--execution-id", receipt["execution_id"]],
                env=env, cwd=self.workspace, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(resumed.stdout), receipt)
        self.assertEqual(self.service.status(self.task)["executions"], 1)
        self.assertEqual(self.service.status(self.task)["evaluations"], 0)

    def test_resumed_session_always_uses_short_prompt_even_after_interruption(self):
        from aka.contracts.agent import TokenUsage
        self.spec["agent"] = {"runtime": "claude"}
        self.spec["budget"] = {"evaluations": 8, "episodes": 2}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="resume-short", start=False)["id"]
        prompts = []
        class Session:
            supports_resume = True
            def invoke(inner, message, *, resume, reasoning_effort):
                prompts.append((resume, message))
                return SimpleNamespace(session_id="persistent-session", exit_status=0, timed_out=False,
                    terminal_usage=TokenUsage(2, 3, 0, 0, 5, "exact"))
            def close(inner): pass
        class Agent:
            def open_session(inner, *args, **kwargs): return Session()
            def close(inner): pass
        run(self.service.root, task, agent_factory=Agent)
        self.assertEqual([r for r, _ in prompts], [False, True])
        self.assertIn("Read the frozen contract", prompts[0][1])
        self.assertNotIn("Read the frozen contract", prompts[1][1])
        # Simulate an interruption state before reopening the same session.
        self.service.store.state(task, "interrupted", "AttributeError: simulated crash")
        with patch.object(self.service, "start"):
            self.service.control(task, "resume", budget={"episodes": 3})
        run(self.service.root, task, agent_factory=Agent)
        self.assertEqual(len(prompts), 3)
        self.assertTrue(prompts[2][0])
        self.assertNotIn("Read the frozen contract", prompts[2][1])
        self.assertIn("Minimize cost, measured in units.", prompts[2][1])

    def test_turn_one_session_id_persisted_before_process_exit(self):
        import threading
        from aka.agent.provider import Agent, AgentOptions
        thread_id = "01234567-89ab-cdef-0123-456789abcdef"
        observed = threading.Event()
        seen = []
        script = (
            "import json, sys, time\n"
            f"print(json.dumps({{'type': 'thread.started', 'thread_id': '{thread_id}'}}), flush=True)\n"
            "time.sleep(30)\n"
        )
        owner = Agent(AgentOptions(timeout_seconds=None))
        try:
            def on_session_id(value):
                seen.append(value)
                observed.set()
            session = owner.open_session("codex", self.workspace.resolve(),
                                         output_directory=(self.root / "sessions").resolve(),
                                         on_session_id=on_session_id)
            with patch("aka.agent.native.fresh_session_command", return_value=[sys.executable, "-c", script]):
                worker = threading.Thread(target=lambda: session.invoke("go", resume=False, reasoning_effort="high"))
                worker.start()
                self.assertTrue(observed.wait(5))
                self.assertEqual(seen, [thread_id])
                self.assertEqual(session.session_id, thread_id)
                self.assertTrue(worker.is_alive())
                session.close()
                worker.join(timeout=5)
                self.assertFalse(worker.is_alive())
        finally:
            owner.close()

    def test_finished_evaluation_recovery_does_not_block_on_measurement_lock(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        from aka.light.tasks.execution import execute
        done_eval = self.service.measure(self.task)
        done_exec = self.service.command(self.task, argv=[sys.executable, "-c", "print('ok')"])
        entered, release = threading.Event(), threading.Event()

        def held_execution(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("Test owner was not released")
            return execute(*args, **kwargs)

        with patch("aka.light.tasks.execution.execute", side_effect=held_execution):
            with ThreadPoolExecutor(max_workers=2) as pool:
                owner = pool.submit(self.service.measure, self.task, role="baseline")
                try:
                    self.assertTrue(entered.wait(5))
                    recovered_eval = self.service.measure(self.task, evaluation_id=done_eval["id"])
                    recovered_exec = self.service.command(self.task, execution_id=done_exec["execution_id"])
                    self.assertEqual(recovered_eval["id"], done_eval["id"])
                    self.assertEqual(recovered_exec["execution_id"], done_exec["execution_id"])
                finally:
                    release.set()
                self.assertEqual(owner.result(timeout=10)["assessment"]["verdict"], "pass")

    def test_bound_session_operations_queue_and_cancel_without_cancelling_task(self):
        from concurrent.futures import ThreadPoolExecutor
        import time
        from aka.light.tasks.runtime import TaskRuntime, invoke
        with TaskRuntime(self.service, self.task) as runtime, patch.dict("os.environ", runtime.environment):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(invoke, "execute", {"argv": [sys.executable, "-c", "import time; time.sleep(0.2); print('first')"]})
                second = pool.submit(invoke, "execute", {"argv": [sys.executable, "-c", "print('second')"]})
                r1 = first.result(timeout=10)
                r2 = second.result(timeout=10)
            self.assertEqual(r1["receipt"]["status"], "completed")
            self.assertEqual(r2["receipt"]["status"], "completed")
            # Now launch a long command and cancel only that evaluation via bound `cancel`.
            with ThreadPoolExecutor(max_workers=1) as pool:
                slow = pool.submit(invoke, "execute", {"argv": [sys.executable, "-c", "import time; time.sleep(30)"]})
                target_id = None
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    events = invoke("events", {})
                    prepared = [e["data"]["evaluation_id"] for e in events if e["kind"] == "evaluation_prepared"]
                    if len(prepared) >= 3:
                        target_id = prepared[-1]
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(target_id)
                cancelled = invoke("cancel", {"evaluation_id": target_id})
                self.assertTrue(cancelled["cancelled"])
                slow_result = slow.result(timeout=10)
            self.assertEqual(slow_result["receipt"]["status"], "cancelled")
            self.assertEqual(self.service.store.task(self.task)["control"], "run")
            after = invoke("execute", {"argv": [sys.executable, "-c", "print('still-running')"]})
            self.assertEqual(after["receipt"]["status"], "completed")

    def test_agent_has_no_default_timeout_and_rejects_agent_seconds_budget(self):
        from aka.agent.provider import AgentOptions, DEFAULT_AGENT_TIMEOUT_SECONDS
        from aka.contracts.agent import TokenUsage
        from aka.light.tasks.binding import validate_budget
        self.assertIsNone(DEFAULT_AGENT_TIMEOUT_SECONDS)
        self.assertIsNone(AgentOptions().timeout_seconds)
        with self.assertRaisesRegex(ValueError, "Budgets require positive integer"):
            validate_budget({"agent_seconds": 3600})
        self.spec["agent"] = {"runtime": "claude"}
        self.spec["budget"] = {"evaluations": 8, "episodes": 1}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="no-timeout", start=False)["id"]
        # Inject legacy agent_seconds into stored manifest to verify worker still passes timeout_seconds=None.
        with self.service.store.transaction() as db:
            row = self.service.store.task(task)
            row["manifest"]["budget"]["agent_seconds"] = 3600
            db.execute("UPDATE tasks SET manifest=? WHERE id=?", (json.dumps(row["manifest"]), task))
        seen_options = []
        class FakeAgent:
            def __init__(inner, options):
                seen_options.append(options)
            def open_session(inner, *args, **kwargs):
                return SimpleNamespace(
                    supports_resume=True,
                    invoke=lambda message, *, resume, reasoning_effort: SimpleNamespace(
                        session_id="s1", exit_status=0, timed_out=False,
                        terminal_usage=TokenUsage(1, 1, 0, 0, 2, "exact"),
                    ),
                    close=lambda: None,
                )
            def close(inner): pass
        with patch("aka.agent.provider.Agent", FakeAgent), patch("aka.light.tasks.agents.preflight"):
            run(self.service.root, task)
        self.assertEqual(len(seen_options), 1)
        self.assertIsNone(seen_options[0].timeout_seconds)

    def test_continuation_prompt_compares_baseline_to_current_best(self):
        from aka.light.tasks.continuation import continuation_prompt
        goal = MetricObjective({"metrics": [{"name": "geomean", "unit": "us", "direction": "minimize"}]})

        def record_eval(eval_id, role, created, s1, s2, *, verdict="pass", complete=True, state="finished"):
            gm = (s1 * s2) ** 0.5
            payload = {
                "verdict": verdict,
                "complete": complete,
                "environment": "gpu-a",
                "metrics": [
                    {"name": "geomean", "value": gm, "unit": "us", "context": ""},
                    {"name": "latency", "value": s1, "unit": "us", "context": "M1"},
                    {"name": "latency", "value": s2, "unit": "us", "context": "M16"},
                ],
                "reason": "",
                "failure_kind": "",
                "details": {},
            }
            with self.service.store.transaction() as db:
                db.execute(
                    "INSERT INTO evaluations(id,task_id,candidate_id,revision,scope,role,state,plan,assessment,created) "
                    "VALUES(?,?,?,?,'acceptance',?,?,?, ?,?)",
                    (eval_id, self.task, "cand-" + eval_id, "rev-" + eval_id, role, state, "{}", json.dumps(payload), created),
                )

        # Baseline only -> baseline → —
        record_eval("eval-base", "baseline", 1.0, 20.0, 40.0)
        msg_base = continuation_prompt(self.service, self.task, goal)
        self.assertIn("Latency in µs (baseline → current best)", msg_base)
        self.assertIn("20.000 → —", msg_base)
        self.assertIn("40.000 → —", msg_base)

        # Add a fast candidate (best), then a later slower passing candidate:
        # prompt must still compare baseline → current best (not the regressed latest).
        record_eval("eval-fast", "candidate", 2.0, 10.0, 20.0)
        record_eval("eval-slow", "candidate", 3.0, 15.0, 30.0)
        msg_best = continuation_prompt(self.service, self.task, goal)
        self.assertIn("Latency in µs (baseline → current best)", msg_best)
        self.assertIn("20.000 → 10.000", msg_best)
        self.assertIn("40.000 → 20.000", msg_best)
        self.assertNotIn("15.000", msg_best)
        self.assertNotIn("no complete passing measurement", msg_best)

        # Add a failed latest acceptance evaluation -> keeps baseline → current best and appends failure notice.
        record_eval("eval-fail", "candidate", 4.0, 9.0, 18.0, verdict="fail", complete=True)
        msg_fail = continuation_prompt(self.service, self.task, goal)
        self.assertIn("20.000 → 10.000", msg_fail)
        self.assertIn("Latest acceptance evaluation eval-fail: fail (no complete passing measurement).", msg_fail)

    def test_baseline_hardware_info_appears_in_initial_prompt(self):
        from aka.light.tasks.worker import prompt
        baseline = self.service.measure(self.task, role="baseline")
        self.assertEqual(baseline["assessment"]["verdict"], "pass")
        self.assertIsInstance(baseline["assessment"]["details"].get("hardware"), dict)
        # Inject realistic GPU hardware metadata to verify initial prompt formatting.
        gpu_hw = {
            "device_name": "NVIDIA H100",
            "arch": "sm_90",
            "sm_count": 132,
            "warp_size": 32,
            "gpu_count": 1,
            "total_memory_gib": 80.0,
            "l2_cache_mib": 50.0,
            "shared_memory_per_block_kib": 227.0,
            "shared_memory_per_sm_kib": 228.0,
            "memory_bandwidth_gb_s": 3350.0,
            "max_sm_clock_mhz": 1980,
            "driver_version": "570.86",
            "cuda_version": "12.8",
            "torch_version": "2.6.0",
            "tools": ["nvcc", "ncu", "nvdisasm"],
        }
        updated = dict(baseline["assessment"])
        updated["details"] = {**updated.get("details", {}), "hardware": gpu_hw}
        with self.service.store.transaction() as db:
            db.execute("UPDATE evaluations SET assessment=? WHERE id=?", (json.dumps(updated), baseline["id"]))
        task, _, goal = self.service.bind(self.task)
        rendered = prompt(self.service, self.task, task["manifest"], goal)
        self.assertIn("Target hardware", rendered)
        self.assertIn("NVIDIA H100 (sm_90, 132 SMs, warp size 32)", rendered)
        self.assertIn("80.0 GiB, 50.0 MiB L2 cache, 227.0 KiB max shared memory/block (228.0 KiB/SM), ~3350.0 GB/s peak bandwidth", rendered)
        self.assertIn("Target tools: nvcc, ncu, nvdisasm", rendered)

    def test_case_runner_profile_and_sass_skip_timing_warmup_and_summarize(self):
        import os
        import stat
        import subprocess
        work = self.root / "case-runner-test"
        work.mkdir()
        bin_dir = work / "bin"
        bin_dir.mkdir()
        fake_ncu = bin_dir / "ncu"
        fake_ncu.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            "if '--import' in args:\n"
            "    if '--csv' in args:\n"
            "        print('ID,Kernel Name,Grid Size,Block Size,Metric Name,Metric Unit,Metric Value')\n"
            "        print('0,gemm_kernel,\"(148,1,1)\",\"(256,1,1)\",Duration,usecond,4.25')\n"
            "        print('0,gemm_kernel,\"(148,1,1)\",\"(256,1,1)\",Compute (SM) Throughput,%,82.5')\n"
            "        print('0,gemm_kernel,\"(148,1,1)\",\"(256,1,1)\",DRAM Throughput,%,71.2')\n"
            "        print('0,gemm_kernel,\"(148,1,1)\",\"(256,1,1)\",Achieved Occupancy,%,62.5')\n"
            "        print('0,gemm_kernel,\"(148,1,1)\",\"(256,1,1)\",Registers Per Thread,register/thread,128')\n"
            "    elif 'sass' in args:\n"
            "        print('Function : gemm_kernel')\n"
            "        print('/*0000*/ HMMA.16816.F32 R4, R2, R6, R4 ;')\n"
            "        print('/*0010*/ HMMA.16816.F32 R8, R2, R6, R8 ;')\n"
            "        print('/*0020*/ LDL.E R10, [R0] ;')\n"
            "        print('/*0030*/ STL.E [R0], R10 ;')\n"
            "    else:\n"
            "        print('Full NCU details text')\n"
            "    raise SystemExit(0)\n"
            "if '--clock-control' in args and args[args.index('--clock-control') + 1] == 'base':\n"
            "    sys.stderr.write('ERR_NVGPUCTRPERM: clock lock denied\\n')\n"
            "    raise SystemExit(1)\n"
            "idx = args.index('--export') + 2\n"
            "child = subprocess.run(args[idx:])\n"
            "pathlib.Path('aka-case.ncu-rep').write_bytes(b'fake-rep')\n"
            "raise SystemExit(child.returncode)\n"
        )
        fake_ncu.chmod(fake_ncu.stat().st_mode | stat.S_IEXEC)
        # Harness emits pass WITHOUT latency when AKA_CASE_MODE != measure, and checks warmup env.
        harness = work / "harness.py"
        harness.write_text(
            "import json, os\n"
            "assert int(os.environ['AKA_CASE_WARMUP']) >= 10\n"
            "print('AKA_TASK_RESULT=' + json.dumps({'verdict': 'pass', 'complete': True, 'metrics': []}))\n"
        )
        runner = Path(__file__).resolve().parents[1] / "src/aka/light/tasks/case_runner.py"
        base_env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}", "AKA_CASE_ID": "op/M1"}

        prof = subprocess.run([sys.executable, str(runner), sys.executable, str(harness)],
                              cwd=work, env={**base_env, "AKA_CASE_MODE": "profile"},
                              capture_output=True, text=True, check=True)
        prof_lines = [l.removeprefix("AKA_CASE_SUMMARY=") for l in prof.stdout.splitlines() if l.startswith("AKA_CASE_SUMMARY=")]
        self.assertEqual(len(prof_lines), 1)
        prof_summary = json.loads(prof_lines[0])
        self.assertEqual(prof_summary["clock_control"], "none")
        self.assertEqual(prof_summary["warmup"], 10)
        self.assertEqual(prof_summary["kernels"][0]["duration_us"], 4.25)
        self.assertEqual(prof_summary["kernels"][0]["registers_per_thread"], 128)
        self.assertTrue((work / "aka-case.profile.txt").is_file())

        sass = subprocess.run([sys.executable, str(runner), sys.executable, str(harness)],
                              cwd=work, env={**base_env, "AKA_CASE_MODE": "sass"},
                              capture_output=True, text=True, check=True)
        self.assertNotIn("/*0000*/", sass.stdout)  # Raw SASS is written to file, not dumped to stdout.
        sass_lines = [l.removeprefix("AKA_CASE_SUMMARY=") for l in sass.stdout.splitlines() if l.startswith("AKA_CASE_SUMMARY=")]
        self.assertEqual(len(sass_lines), 1)
        sass_summary = json.loads(sass_lines[0])
        self.assertEqual(sass_summary["total_instructions"], 4)
        self.assertEqual(sass_summary["local_loads"], 1)
        self.assertEqual(sass_summary["local_stores"], 1)
        self.assertEqual(sass_summary["top_opcodes"][0], {"opcode": "HMMA", "count": 2})
        self.assertTrue((work / "aka-case.sass.txt").is_file())

    def test_results_summary_and_events_tail_and_kind_filters(self):
        import contextlib
        import io
        from aka.cli import main as cli_main
        from aka.light.tasks.runtime import TaskRuntime
        # Populate baseline + 7 published candidates + 1 unsubmitted passing candidate + 60 events.
        with self.service.store.transaction() as db:
            for idx, (eid, role, cost, publish) in enumerate([
                ("eval-b", "baseline", 20.0, False),
                ("eval-c1", "candidate", 15.0, True),
                ("eval-c2", "candidate", 12.0, True),
                ("eval-c3", "candidate", 10.0, True),
                ("eval-c4", "candidate", 14.0, True),
                ("eval-c5", "candidate", 13.0, True),
                ("eval-c6", "candidate", 11.0, True),
                ("eval-c7", "candidate", 16.0, True),
                ("eval-unsub", "candidate", 9.5, False),
            ], start=1):
                assess = {
                    "verdict": "pass",
                    "complete": True,
                    "environment": "gpu-a",
                    "metrics": [{"name": "cost", "value": cost, "unit": "units", "context": ""}],
                    "reason": "",
                    "failure_kind": "",
                    "details": {"big_blob": "x" * 2000},
                }
                db.execute(
                    "INSERT INTO evaluations(id,task_id,candidate_id,revision,scope,role,state,plan,assessment,created) "
                    "VALUES(?,?,?,?,'acceptance',?,'finished','{}',?,?)",
                    (eid, self.task, "src-" + eid, "rev-" + eid, role, json.dumps(assess), float(idx)),
                )
                if publish:
                    db.execute(
                        "INSERT INTO submissions VALUES(?,?,?,?,?,?)",
                        ("cand-" + eid, self.task, "src-" + eid, eid, "rev-" + eid, float(idx)),
                    )
            for i in range(60):
                kind = "integration_feedback" if i % 20 == 0 else "evaluation_prepared"
                self.service.store.emit(db, self.task, kind, {"index": i})

        with TaskRuntime(self.service, self.task) as runtime, patch.dict("os.environ", runtime.environment):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli_main(["results"]), 0)
            summary = json.loads(out.getvalue())
            self.assertEqual(summary["counts"], {"candidates": 7, "evaluations": 9, "frontier": 1})
            self.assertEqual(summary["frontier"], ["cand-eval-c3"])
            self.assertEqual(len(summary["top_candidates"]), 5)
            self.assertEqual(len(summary["recent_evaluations"]), 5)
            self.assertEqual([u["id"] for u in summary["unsubmitted_passing"]], ["eval-unsub"])
            self.assertNotIn("big_blob", out.getvalue())

            out_full = io.StringIO()
            with contextlib.redirect_stdout(out_full):
                self.assertEqual(cli_main(["results", "--full"]), 0)
            self.assertLess(len(out.getvalue()), len(out_full.getvalue()))

            out_eval = io.StringIO()
            with contextlib.redirect_stdout(out_eval):
                self.assertEqual(cli_main(["results", "--evaluation-id", "eval-unsub"]), 0)
            self.assertEqual(json.loads(out_eval.getvalue())["evaluation"]["id"], "eval-unsub")

            out_ev_default = io.StringIO()
            with contextlib.redirect_stdout(out_ev_default):
                self.assertEqual(cli_main(["events"]), 0)
            ev_default = json.loads(out_ev_default.getvalue())
            self.assertEqual(len(ev_default), 50)
            self.assertEqual(ev_default[-1]["data"]["index"], 59)

            out_ev_tail = io.StringIO()
            with contextlib.redirect_stdout(out_ev_tail):
                self.assertEqual(cli_main(["events", "--tail", "3", "--kind", "integration_feedback"]), 0)
            ev_tail = json.loads(out_ev_tail.getvalue())
            self.assertEqual([e["data"]["index"] for e in ev_tail], [0, 20, 40])

    def test_local_execution_cancels_running_process(self):
        import threading
        from aka.light.execution.task_transport import execute
        cancel = threading.Event()
        timer = threading.Timer(0.3, cancel.set)
        timer.start()
        try:
            receipt = execute(EvaluationPlan("local", {
                "argv": [sys.executable, "-u", "-c", "import time; print('started'); time.sleep(30)"],
                "files": {}}), {"backend": "local", "timeout_s": 10}, self.root,
                "cancel-test", "", lambda _: None, lambda: "cancel" if cancel.is_set() else "run")
        finally:
            timer.join()
        self.assertEqual(receipt.status, "cancelled")
        self.assertIn("started", receipt.payload["stdout"])
        self.assertNotEqual(receipt.payload["exit_code"], 0)

    def test_research_execution_is_freeform_and_never_acceptance(self):
        from aka.light.tasks.runtime import TaskRuntime, invoke
        import base64
        with TaskRuntime(self.service, self.task) as runtime, patch.dict("os.environ", runtime.environment):
            with patch("aka.light.tasks.adapters.command.Adapter.prepare", side_effect=AssertionError("not an adapter command")):
                result = invoke("execute", {"argv": [sys.executable, "probe.py"],
                    "files": {"probe.py": "from pathlib import Path; print('research'); Path('output.txt').write_text('artifact')"},
                    "outputs": ["output.txt"]})
            self.assertEqual(result["receipt"]["status"], "completed")
            artifact = result["receipt"]["payload"]["artifacts"]["output.txt"]["base64"]
            self.assertEqual(base64.b64decode(artifact), b"artifact")
            with self.assertRaisesRegex(ValueError, "candidate acceptance"):
                self.service.submit_candidate(self.task, result["execution_id"])
            with patch("aka.light.tasks.execution.execute", side_effect=AssertionError("no replay")):
                self.assertEqual(invoke("execute", {"execution_id": result["execution_id"]}), result)

    def test_installed_binding_and_executor_extensions_share_common_loop(self):
        import aka
        from aka.light.tasks.api import bind_package
        from aka.light.execution.contract import BackendCapabilities, JobResult, ResourceIdentity
        (self.root / "module.json").write_text(json.dumps(self.spec["config"]))
        def bind(**values): return bind_package(adapter="module.v1", **values)
        entry = SimpleNamespace(load=lambda: bind)
        with patch("aka.light.tasks.api.entry_points", return_value=[entry]):
            job = aka.submit(adapter="team.module.v1", source=self.root, baseline=self.source,
                execution={"backend": "test-provider"}, objective=self.spec["objective"],
                root=self.service.root, key="plugin", agent={}, start=False)
        commands = []
        class Provider:
            capabilities = BackendCapabilities()
            resource_identity = ResourceIdentity("test-provider")
            def __init__(self, **context): pass
            def run(self, command):
                commands.append(command)
                return JobResult(0, 'AKA_TASK_RESULT={"verdict":"pass","complete":true,"environment":"test","metrics":[{"name":"cost","unit":"units","value":1}]}', exit_code=0)
        with patch("importlib.metadata.entry_points", return_value=[SimpleNamespace(load=lambda: Provider)]):
            run(self.service.root, job.id)
        self.assertEqual(len(commands), 2)
        self.assertEqual(len(job.results()["candidates"]), 1)

    def test_worker_recovery_abandons_unadmitted_research_and_replays_agate_idempotently(self):
        self.spec["target"] = {"backend": "agate", "gpu": "H100"}
        self.write_spec()
        task = self.service.submit(self.spec_path, idempotency_key="agate-recover", start=False)["id"]
        with patch("aka.light.tasks.execution.execute", side_effect=TimeoutError("503 during dev submit")):
            with self.assertRaises(TimeoutError):
                self.service.command(task, argv=["python3", "-c", "print(1)"])
        with patch("aka.light.tasks.execution.execute", side_effect=TimeoutError("503 during baseline submit")):
            with self.assertRaises(TimeoutError):
                self.service.measure(task, role="baseline")
        ok_receipt = ExecutionReceipt("completed", {
            "stdout": 'AKA_TASK_RESULT={"verdict":"pass","complete":true,"environment":"h100","metrics":[{"name":"cost","unit":"units","value":1}]}\n',
        }, "ev-ok")
        with patch("aka.light.tasks.execution.execute", return_value=ok_receipt) as execute:
            run(self.service.root, task)
        self.assertEqual(execute.call_count, 2)  # Recovered baseline + initial candidate; abandoned research NOT replayed.
        status = self.service.status(task)
        self.assertEqual(status["state"], "awaiting_candidate")
        self.assertEqual(status["executions"], 0)  # Unadmitted research does not burn execution budget.
        self.assertEqual(status["candidates"], 1)

    def test_research_scratch_pruning_cas_plan_and_wal_indexes(self):
        from aka.light.tasks.content import materialize
        from aka.light.execution.remote_cache import Store as ContentStore
        with self.service.store.connect() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0].lower(), "wal")
            indexes = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            self.assertIn("idx_evaluations_task_role_state", indexes)
        workspace = self.service.directory(self.task) / "workspace"
        extra = {f"scratch/bench_v{i}.py": f"print({i})\n".encode() for i in range(1, 15)}
        extra["scratch/helper_lib.py"] = b"VALUE = 42\n"
        extra["scratch/bench_v15.py"] = b"import helper_lib\nprint(helper_lib.VALUE)\n"
        extra["scratch/research-log.md"] = b"notes\n"
        materialize(workspace, extra)
        receipt = ExecutionReceipt("completed", {"stdout": "42\n", "exit_code": 0}, "local-ok")
        with patch("aka.light.tasks.execution.execute", return_value=receipt):
            out = self.service.command(self.task, argv=["python3", "scratch/bench_v15.py"])
        record = self.service.store.evaluation(out["execution_id"])
        req = record["plan"]["request"]
        self.assertNotIn("files", req)
        self.assertIn("files_ref", req)
        packaged = ContentStore(self.service.root / "content-v2").files(req["files_ref"])
        self.assertIn("compute.py", packaged)
        self.assertIn("scratch/bench_v15.py", packaged)
        self.assertIn("scratch/helper_lib.py", packaged)
        self.assertNotIn("scratch/bench_v1.py", packaged)
        self.assertNotIn("scratch/research-log.md", packaged)

    def test_persistent_task_build_cache_paths(self):
        from aka.light.execution.task import TaskExecutor
        eval_dir = self.service.directory(self.task) / "evaluations" / "eval-1"
        local_exec = TaskExecutor(target={"backend": "local"}, directory=eval_dir,
                                  execution_id="eval-1", previous_job="", on_job=lambda _: None, control=lambda: "run")
        self.assertEqual(local_exec._cache_base(), str(self.service.root / "build-cache" / self.task))
        agate_exec = TaskExecutor(target={"backend": "agate", "gpu": "H100"}, directory=eval_dir,
                                  execution_id="eval-1", previous_job="", on_job=lambda _: None, control=lambda: "run")
        self.assertEqual(agate_exec._cache_base(), f"/tmp/aka-cache/{self.task}")
        ephemeral = TaskExecutor(target={"backend": "agate", "gpu": "H100", "config": {"cache": {"build_cache": "ephemeral"}}},
                                 directory=eval_dir, execution_id="eval-1", previous_job="", on_job=lambda _: None, control=lambda: "run")
        self.assertEqual(ephemeral._cache_base(), ".aka-cache")

    def test_atrex_bench_hardware_prompt_and_case_compat(self):
        from aka.light.tasks.case_cli import run_case
        from aka.light.tasks.worker import hardware_prompt
        from aka.light.execution.remote_cache import Store as ContentStore
        contract = self.root / "atrex-contract"
        contract.mkdir()
        (contract / "shapes.json").write_text(json.dumps({"0": {"init_kwargs": {}, "input_kwargs": {"n": 16}}}))
        (contract / "input.py").write_text("def _make_inputs(n): return {'x': n}\n")
        (contract / "reference.py").write_text("class Model:\n def forward(self, x): return x + x\n")
        src = self.root / "atrex-src"
        src.mkdir()
        (src / "solution.py").write_text("class Model:\n def forward(self, x): return x * 2\n")
        spec_path = self.root / "atrex-task.json"
        spec_path.write_text(json.dumps({
            "schema_version": 1, "adapter": "atrex-bench", "contract": "atrex-contract",
            "seed": "atrex-src", "target": {"backend": "agate", "gpu": "GPU-X"},
            "config": {"name": "vec", "entry": "solution.py", "runner_overrides": {"warmup_iters": 7}},
            "objective": {"metrics": [{"name": "latency_geomean", "unit": "us", "direction": "minimize"}]},
        }))
        task_id = self.service.submit(spec_path, idempotency_key="atrex-compat", start=False)["id"]
        # Baseline eval receipt populates hardware_prompt from result.environment.
        eval_receipt = ExecutionReceipt("completed", {
            "status": "succeeded",
            "result": {
                "passed": True,
                "environment": {
                    "gpu_name": "GPU-X", "gpu_arch": "sm_89", "clock_sm_max_mhz": 1500,
                    "driver_version": "550.1", "runtime_version": "12.4", "torch_version": "2.6.0", "triton_version": "3.2.0",
                },
                "performance": {"per_shape_ms": {"0": 0.1}},
            },
        }, "ev-base")
        with patch("aka.light.tasks.execution.execute", return_value=eval_receipt):
            self.service.measure(task_id, role="baseline")
        hw_text = hardware_prompt(self.service, task_id, self.service.store.task(task_id)["manifest"])
        self.assertIn("GPU-X (sm_89)", hw_text)
        self.assertIn("max SM 1500 MHz", hw_text)
        self.assertIn("CUDA 12.4", hw_text)
        self.assertIn("Triton 3.2.0", hw_text)
        # aka case --list and --case-id work on Atrex-Bench without contract/case.json.
        listed = run_case(self.service, task_id, list_only=True)
        self.assertEqual(list(listed["cases"]), ["0"])
        captured = []
        def fake_exec(plan, *args, **kwargs):
            captured.append(plan)
            return ExecutionReceipt("completed", {"stdout": 'AKA_CASE_RESULT={"case":"0","latency_us":12.5,"details":{}}\n', "exit_code": 0}, "dv-case")
        with patch("aka.light.tasks.execution.execute", side_effect=fake_exec):
            out = run_case(self.service, task_id, case_id="0", mode="measure")
        self.assertEqual(out["measurement"]["latency_us"], 12.5)
        req = captured[0].request
        self.assertIn("aka_atrex_case.py", req["argv"])
        self.assertIn("solution.py", req["argv"])
        self.assertEqual(req["environment"]["AKA_CASE_WARMUP"], "7")
        files = ContentStore(self.service.root / "content-v2").files(req["files_ref"])
        self.assertIn("aka_atrex_case.py", files)
        self.assertIn("candidate/solution.py", files)

    def test_results_and_measure_include_shape_comparison_and_parent_feedback(self):
        from aka.light.tasks.runtime import TaskRuntime, invoke
        (self.contract / "shapes.json").write_text(json.dumps({
            "s0": {"init_kwargs": {"bk": 128}, "input_kwargs": {"m": 16}},
            "s1": {"init_kwargs": {"bk": 128}, "input_kwargs": {"m": 64}},
        }))
        self.spec["objective"] = {"metrics": [{"name": "latency_geomean", "unit": "us", "direction": "minimize"}]}
        self.write_spec()
        task_id = self.service.submit(self.spec_path, idempotency_key="lat-compare", start=False)["id"]
        with self.service.store.transaction() as db:
            base_assess = {
                "verdict": "pass", "complete": True, "environment": "gpu-a",
                "metrics": [
                    {"name": "latency", "value": 100.0, "unit": "us", "context": "s0"},
                    {"name": "latency", "value": 200.0, "unit": "us", "context": "s1"},
                    {"name": "latency_geomean", "value": 141.421, "unit": "us", "context": ""},
                ], "reason": "", "failure_kind": "", "details": {},
            }
            db.execute(
                "INSERT INTO evaluations(id,task_id,candidate_id,revision,scope,role,state,plan,assessment,created) "
                "VALUES('eval-base-lat',?,'src-b','rev-b','acceptance','baseline','finished','{}',?,1.0)",
                (task_id, json.dumps(base_assess)),
            )
            self.service.store.emit(db, task_id, "integration_feedback", {"note": "prioritize s1"})
        receipt = ExecutionReceipt("completed", {
            "stdout": 'AKA_TASK_RESULT=' + json.dumps({
                "verdict": "pass", "complete": True, "environment": "gpu-a",
                "metrics": [
                    {"name": "latency", "value": 50.0, "unit": "us", "context": "s0"},
                    {"name": "latency", "value": 50.0, "unit": "us", "context": "s1"},
                    {"name": "latency_geomean", "value": 50.0, "unit": "us", "context": ""},
                ],
            }) + "\n",
        }, "ev-1")
        with TaskRuntime(self.service, task_id) as rt, patch.dict("os.environ", rt.environment), \
             patch("aka.light.tasks.execution.execute", return_value=receipt):
            measured = invoke("measure", {})
            self.assertIn("comparison", measured)
            self.assertEqual(measured["comparison"]["shape_header"], "(init.bk, m)")
            self.assertTrue(measured["comparison"]["is_new_best"])
            self.assertAlmostEqual(measured["comparison"]["speedup_vs_baseline"], 2.828, places=2)
            self.assertEqual(len(measured["comparison"]["shapes"]), 2)
            self.assertEqual(measured["parent_feedback"][0]["note"], "prioritize s1")
            invoke("submit-candidate", {"evaluation_id": measured["id"]})
            summary = invoke("results", {"summary": True})
            self.assertIn("shape_comparison", summary)
            self.assertEqual(summary["shape_comparison"]["shape_header"], "(init.bk, m)")
            self.assertAlmostEqual(summary["shape_comparison"]["speedup_vs_baseline"], 2.828, places=2)
            self.assertEqual(summary["parent_feedback"][0]["note"], "prioritize s1")

    def test_atrex_case_harness_executes_pass_and_fail_cases(self):
        import contextlib, io, types
        from aka.light.tasks import atrex_case_harness
        class FakeTensor:
            def __init__(self, vals):
                self.vals = [float(v) for v in vals]
                self.shape = (len(self.vals),)
                self.dtype = "fp32"
            def detach(self): return self
            def clone(self): return FakeTensor(self.vals)
            def to(self, _): return self
            def float(self): return self
            def is_floating_point(self): return True
            def abs(self): return FakeTensor([abs(v) for v in self.vals])
            def __sub__(self, other): return FakeTensor([a - b for a, b in zip(self.vals, other.vals)])
            def __truediv__(self, other): return FakeTensor([a / b for a, b in zip(self.vals, other.vals)])
            def clamp_min(self, m): return FakeTensor([max(v, m) for v in self.vals])
            def max(self): return SimpleNamespace(item=lambda: max(self.vals))
            def any(self): return any(self.vals)
            def __invert__(self): return FakeTensor([0 if v else 1 for v in self.vals])
            def __getitem__(self, mask): return FakeTensor([v for v, m in zip(self.vals, mask.vals) if m])
        fake_torch = types.ModuleType("torch")
        fake_torch.float32, fake_torch.float64 = "fp32", "fp64"
        fake_torch.nn = SimpleNamespace(Module=type("Module", (), {}))
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
        fake_torch.device = lambda name: name
        fake_torch.manual_seed = lambda s: None
        fake_torch.no_grad = contextlib.nullcontext
        fake_torch.is_tensor = lambda x: isinstance(x, FakeTensor)
        fake_torch.isnan = lambda x: FakeTensor([0 for _ in x.vals])
        fake_torch.equal = lambda a, b: a.vals == b.vals
        fake_torch.allclose = lambda a, b, atol=1e-4, rtol=1e-4: all(abs(x - y) <= atol + rtol * abs(y) for x, y in zip(a.vals, b.vals))
        fake_torch.tensor = lambda vals: FakeTensor(vals)
        contract = self.root / "h-contract"; contract.mkdir()
        (contract / "shapes.json").write_text(json.dumps({"0": {"init_kwargs": {"scale": 2}, "input_kwargs": {"n": 4}}}))
        (contract / "input.py").write_text("import torch\ndef _make_inputs(n): return {'x': torch.tensor(list(range(n)))}\n")
        (contract / "reference.py").write_text("import torch\nclass Model:\n def __init__(self, scale): self.scale = scale\n def forward(self, x): return torch.tensor([v * self.scale for v in x.vals])\n")
        cand = self.root / "h-cand"; cand.mkdir()
        (cand / "solution.py").write_text("import torch\nclass Model:\n def __init__(self, scale): self.scale = scale\n def forward(self, x): return torch.tensor([v * self.scale for v in x.vals])\n")
        with patch.dict(sys.modules, {"torch": fake_torch}), patch.dict("os.environ", {"AKA_CASE_WARMUP": "1", "AKA_CASE_REPEAT": "3"}):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = atrex_case_harness.main(["--contract", str(contract), "--candidate", str(cand), "--case-id", "0", "--entry", "solution.py"])
            self.assertEqual(rc, 0)
            rec = json.loads(buf.getvalue().strip().removeprefix("AKA_TASK_RESULT="))
            self.assertEqual(rec["verdict"], "pass")
            self.assertEqual(rec["metrics"][0]["context"], "0")
            # Now break candidate and verify mismatch is caught cleanly.
            (cand / "solution.py").write_text("import torch\nclass Model:\n def __init__(self, scale): self.scale = scale\n def forward(self, x): return torch.tensor([v * 99 for v in x.vals])\n")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = atrex_case_harness.main(["--contract", str(contract), "--candidate", str(cand), "--case-id", "0", "--entry", "solution.py"])
            self.assertEqual(rc2, 0)
            rec2 = json.loads(buf2.getvalue().strip().removeprefix("AKA_TASK_RESULT="))
            self.assertEqual(rec2["verdict"], "fail")
            self.assertIn("Value mismatch", rec2["reason"])


class ExecutionRouteTests(unittest.TestCase):
    def test_rejected_declaration_is_failed_but_ambiguous_submission_is_not_replayed(self):
        from aka.light.execution.task_transport import execute
        class GatewayError(Exception):
            def __init__(self, status):
                self.status, self.reason, self.details, self.payload = status, "invalid_source", {"field": "candidate"}, {"status": status}
        with patch.dict(sys.modules, {"atrex_gateway_client.errors": SimpleNamespace(GatewayError=GatewayError)}), \
             patch("aka.light.execution.task_transport.time.sleep"):
            for status in (400, 422, 500, 503, None):
                with self.subTest(status=status), patch("aka.light.execution.task_transport.gateway_client") as factory:
                    client = factory.return_value
                    client.submit_job.side_effect = GatewayError(status)
                    args = (EvaluationPlan("dev", {"command": "true", "files": {}}),
                            {"backend": "agate", "gpu": "H100"}, Path("unused"), "rejection", "",
                            lambda value: self.fail("Rejected request produced a job"), lambda: "run")
                    if status in (400, 422):
                        receipt = execute(*args)
                        self.assertEqual(receipt.status, "failed")
                        self.assertEqual(receipt.payload["error"]["details"], {"field": "candidate"})
                        self.assertEqual(client.submit_job.call_count, 1)
                    elif status == 503:
                        with self.assertRaises(GatewayError):
                            execute(*args)
                        self.assertGreater(client.submit_job.call_count, 1)
                    else:
                        with self.assertRaises(GatewayError):
                            execute(*args)
                        self.assertEqual(client.submit_job.call_count, 1)
                    client.get_job.assert_not_called()

    def test_agate_transient_503_retries_uploads_submit_and_poll_and_fails_cleanly_before_admission(self):
        from aka.light.execution.task_transport import execute
        class GatewayError(Exception):
            def __init__(self, status):
                self.status, self.reason, self.details, self.payload = status, "unavailable", {}, {"status": status}
        with patch.dict(sys.modules, {"atrex_gateway_client.errors": SimpleNamespace(GatewayError=GatewayError)}), \
             patch("aka.light.execution.task_transport.time.sleep"):
            # Transient 503 on submit_job and get_job succeeds idempotently on retry.
            with patch("aka.light.execution.task_transport.gateway_client") as factory:
                client = factory.return_value
                client.submit_job.side_effect = [GatewayError(503), GatewayError(502), {"job_id": "dv-retry"}]
                client.get_job.side_effect = [GatewayError(503), {"status": "succeeded", "command_ok": True, "result": {"stdout": "ok"}}]
                jobs = []
                receipt = execute(EvaluationPlan("dev", {"command": "echo ok", "files": {}}),
                                  {"backend": "agate", "gpu": "H100"}, Path("unused"), "eval-retry", "",
                                  jobs.append, lambda: "run")
                self.assertEqual(receipt.status, "completed")
                self.assertEqual(jobs, ["dv-retry"])
                self.assertEqual(client.submit_job.call_count, 3)
                self.assertEqual(client.get_job.call_count, 2)
            # Exhausted 503 on prepare_uploads never submitted a job -> clean failed receipt with submission_not_admitted.
            with tempfile.TemporaryDirectory() as tmp, patch("aka.light.execution.task_transport.gateway_client") as factory:
                client = factory.return_value
                client.prepare_uploads.side_effect = GatewayError(503)
                big = {"big.py": "x" * (130 * 1024)}
                receipt = execute(EvaluationPlan("dev", {"command": "echo ok", "files": big}),
                                  {"backend": "agate", "gpu": "H100"}, Path(tmp), "eval-upload-503", "",
                                  lambda _: self.fail("should not submit"), lambda: "run")
                self.assertEqual(receipt.status, "failed")
                self.assertTrue(receipt.payload.get("submission_not_admitted"))
                self.assertEqual(receipt.payload["error"]["code"], "infra/upload_failed")
                client.submit_job.assert_not_called()

    def test_binary_archive_transport_reuses_saved_upload(self):
        from aka.light.evaluation.source_transport import uploaded_request
        from aka.light.execution.package import encode_files
        import io,zipfile
        files = {"payload.bin": b"\x00\xff", "main.py": b"print('done')"}
        request = {"command": "python3 main.py", "files": encode_files(files), "spec": {"target_hardware": ["H100"]}}
        uploaded = []
        def reserve(method, path, body, timeout):
            return {"job_id": "reserved", "uploads": [{"path": row["path"], "put_url": "test-url", "upload_ref": "reference"} for row in body["files"]]}
        with tempfile.TemporaryDirectory() as temporary:
            wire = uploaded_request(request, "binary", kind="dev", state_directory=temporary,
                json_call=reserve, upload=lambda url,data: uploaded.append(data))
            again = uploaded_request(request, "binary", kind="dev", state_directory=temporary,
                json_call=lambda *a: self.fail("duplicate reservation"), upload=lambda *a: self.fail("duplicate upload"))
        self.assertEqual(wire, again)
        with zipfile.ZipFile(io.BytesIO(uploaded[0])) as archive:
            self.assertEqual({name:archive.read(name) for name in archive.namelist()}, files)

    def test_native_manifest_preserves_declared_files_build_and_dependencies(self):
        from aka.contracts.task import TaskContext
        from aka.light.tasks.adapters.atrex import Adapter
        from aka.light.evaluation.source_transport import ARCHIVES
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve(); candidate=root/'candidate';candidate.mkdir()
            definition={"schema_version":1,"name":"native","version":"1","source":{"type":"local","files":["kernel.cu","helper.cuh"]},
                "entry_point":{"type":"cuda","symbol":"run","build":{"toolchain":"torch_extension","sources":["kernel.cu"],"cuda_cflags":["-O3"]}},
                "dependencies":[{"id":"headers","kind":"git","repository":"https://example.org/headers.git","ref":"v1"}]}
            (candidate/'solution.json').write_text(json.dumps(definition));(candidate/'kernel.cu').write_text('#include "helper.cuh"\n');(candidate/'helper.cuh').write_text('// header\n')
            contract=Path(__file__).resolve().parents[1]/'examples/task-contracts/native-vector/contract'
            plan=Adapter().prepare(TaskContext(contract,candidate,{}, {"backend":"agate"},"acceptance"))
            self.assertEqual(plan.request['candidate']['entry_point'], definition['entry_point'])
            self.assertEqual(plan.request['candidate']['dependencies'], definition['dependencies'])
            self.assertEqual(set(plan.request[ARCHIVES]['archives/candidate.tar.gz']), {'kernel.cu','helper.cuh'})

    def test_pi_current_cli_resume_and_provider_failure(self):
        from aka.agent.runtime import build_agent_runtime
        from aka.agent.native import fresh_session_command,resume_session_command,session_id_from_stream
        runtime=build_agent_runtime('pi')
        env={'ATREX_PI_SESSION_SETTINGS':json.dumps({'provider':'example','model':'model-a'})}
        first=fresh_session_command('prompt','hint','max','pi',runtime=runtime,environment=env)
        again=resume_session_command('next','native-id','high','pi',runtime=runtime,environment=env)
        self.assertNotIn('--approve',first);self.assertNotIn('--session-id',first)
        self.assertIn('--print',first);self.assertIn('model-a',first)
        self.assertEqual(again[again.index('--session')+1],'native-id')
        stream=json.dumps({'type':'session','id':'native-id'})+'\n'+json.dumps({'type':'message_end','message':{'role':'assistant','stopReason':'error','errorMessage':'rate limit'}})
        self.assertEqual(session_id_from_stream('pi',stream,'hint'),'native-id')
        self.assertEqual(runtime._adapter.validated_exit_status(stream,0),1)

    def test_removed_gateway_operations_never_submit_or_poll(self):
        from aka.light.tasks.execution import execute
        for kind in ("profile", "compile", "disassemble"):
            for job in ("", "old-job"):
                with self.subTest(kind=kind, job=job), patch("aka.light.execution.task_transport.gateway_client") as client:
                    with self.assertRaisesRegex(ValueError, "eval or dev"):
                        execute(EvaluationPlan(kind, {}), {"backend": "agate"}, Path("unused"),
                                "eval-route", job, lambda value: None, lambda: "run")
                    client.assert_not_called()

    def test_dev_carries_all_diagnostic_commands_and_preserves_receipt(self):
        from aka.light.tasks.execution import execute
        for command in ("ncu --version", "nvcc --version", "cuobjdump --version"):
            with self.subTest(command=command), patch("aka.light.execution.task_transport.gateway_client") as factory:
                client = factory.return_value
                client.submit_job.return_value = {"job_id": "dv-diagnostic"}
                raw = {"status": "succeeded", "command_ok": True, "result": {"stdout": "tool output"}}
                client.get_job.return_value = raw
                jobs = []
                receipt = execute(EvaluationPlan("dev", {"command": command, "files": {}}),
                                  {"backend": "agate", "gpu": "H100", "timeout_s": 60},
                                  Path("unused"), "eval-diagnostic", "", jobs.append, lambda: "run")
                kind, request = client.submit_job.call_args.args
                self.assertEqual((kind, request["command"]), ("dev", command))
                self.assertEqual(request["idempotency_key"], "eval-diagnostic")
                self.assertEqual(jobs, ["dv-diagnostic"])
                self.assertEqual((receipt.status, receipt.payload), ("completed", raw))

    def test_dev_success_still_requires_command_success(self):
        from aka.light.tasks.execution import execute
        with patch("aka.light.execution.task_transport.gateway_client") as factory:
            factory.return_value.submit_job.return_value = {"job_id": "dv-failed-command"}
            factory.return_value.get_job.return_value = {"status": "succeeded", "command_ok": False}
            receipt = execute(EvaluationPlan("dev", {"command": "false"}),
                              {"backend": "agate", "gpu": "H100"}, Path("unused"),
                              "eval-failed-command", "", lambda value: None, lambda: "run")
            self.assertEqual(receipt.status, "failed")

    def test_recovered_job_uses_short_reads_and_observes_cancellation(self):
        from aka.light.tasks.execution import execute
        with patch("aka.light.execution.task_transport.gateway_client") as factory, \
             patch("aka.light.execution.task_transport.time.sleep") as sleep:
            client = factory.return_value
            client.get_job.side_effect = [{"status": "running"}, {"status": "cancelled"}]
            controls = iter(["run", "cancel"])
            receipt = execute(EvaluationPlan("dev", {"command": "unused"}),
                              {"backend": "agate", "gpu": "H100"}, Path("unused"),
                              "eval-existing", "dv-existing", lambda value: None,
                              lambda: next(controls))
            client.submit_job.assert_not_called()
            client.cancel_job.assert_called_once_with("dv-existing")
            self.assertEqual(client.get_job.call_count, 2)
            for args in client.get_job.call_args_list:
                self.assertEqual(args.args, ("dv-existing",))
                self.assertEqual(args.kwargs, {"wait": False})
            sleep.assert_called_once_with(3)
            self.assertEqual(receipt.status, "cancelled")


class ObjectiveTests(unittest.TestCase):
    def test_units_missing_metrics_and_environment(self):
        goal = MetricObjective({"metrics": [{"name": "throughput", "unit": "tokens/s", "direction": "maximize"}]})
        a = Assessment("pass", True, (Metric("throughput", 10, "tokens/s"),), "a")
        b = Assessment("pass", True, (Metric("throughput", 20, "tokens/s"),), "a")
        self.assertEqual(goal.compare(b, a), "better")
        self.assertEqual(goal.compare(b, Assessment("pass", True, a.metrics, "b")), "incomparable")
        self.assertFalse(goal.eligible(Assessment("pass", True, (Metric("throughput", 10, "ms"),))))
        self.assertFalse(goal.eligible(Assessment("pass", True)))

    def test_pareto_and_resource_constraints(self):
        goal = MetricObjective({"ordering": "pareto", "metrics": [
            {"name": "latency", "unit": "us", "direction": "minimize"},
            {"name": "memory", "unit": "bytes", "direction": "minimize"}],
            "constraints": [{"name": "memory", "unit": "bytes", "operator": "le", "limit": 50}]})
        a = Assessment("pass", True, (Metric("latency", 10, "us"), Metric("memory", 10, "bytes")), "gpu")
        b = Assessment("pass", True, (Metric("latency", 5, "us"), Metric("memory", 20, "bytes")), "gpu")
        self.assertEqual(goal.compare(a, b), "incomparable")
        self.assertFalse(goal.eligible(Assessment("pass", True, (Metric("latency", 1, "us"), Metric("memory", 100, "bytes")), "gpu")))


if __name__ == "__main__":
    unittest.main()

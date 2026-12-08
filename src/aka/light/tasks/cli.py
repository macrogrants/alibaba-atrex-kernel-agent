"""CLI for the current Agent session and parent-managed tasks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from .content import document
from .runtime import invoke
from .service import TaskService


def bound_command(operation, argv):
    parser = argparse.ArgumentParser(prog=f"aka {operation}", allow_abbrev=False,
                                     argument_default=argparse.SUPPRESS)
    if operation == "results":
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--summary", action="store_true", help="compact frontier and recent summary (default)")
        mode.add_argument("--full", action="store_true", help="return all candidates and full evaluations")
        mode.add_argument("--evaluation-id", metavar="ID", help="inspect one evaluation in detail")
        mode.add_argument("--candidate-id", metavar="ID", help="inspect one published candidate in detail")
        parser.add_argument("--top", type=int, metavar="N", help="number of top candidates to include in summary")
    elif operation == "events":
        parser.add_argument("--after", type=int, metavar="SEQ")
        parser.add_argument("--tail", type=int, metavar="N", help="return the latest N matching events")
        parser.add_argument("--kind", action="append", metavar="KIND", help="filter by event kind (repeatable or comma-separated)")
        parser.add_argument("--all", action="store_true", help="return up to 1000 events from --after instead of the latest 50")
    elif operation == "measure":
        parser.add_argument("--scope")
        parser.add_argument("--evaluation-id", metavar="ID")
    elif operation == "cancel":
        parser.add_argument("evaluation_id", metavar="ID")
    elif operation == "submit-candidate":
        parser.add_argument("--evaluation-id", required=True, metavar="ID")
    options = vars(parser.parse_args(argv))
    if operation == "results":
        full = options.pop("full", False)
        if not full and "evaluation_id" not in options and "candidate_id" not in options:
            options["summary"] = True
    elif operation == "events":
        show_all = options.pop("all", False)
        if not show_all and "after" not in options and "tail" not in options:
            options["tail"] = 50
    print(document(invoke(operation, options)))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aka task")
    parser.add_argument("--root", default=str(Path.home() / ".atrex" / "aka-tasks"))
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("spec")
    submit.add_argument("--key", required=True)
    submit.add_argument("--no-start", action="store_true")
    for name in ("status", "start", "work"):
        commands.add_parser(name).add_argument("task_id")
    results_cmd = commands.add_parser("results")
    results_cmd.add_argument("task_id")
    results_cmd.add_argument("--summary", action="store_true")
    results_cmd.add_argument("--top", type=int)
    results_cmd.add_argument("--evaluation-id")
    results_cmd.add_argument("--candidate-id")
    events = commands.add_parser("events")
    events.add_argument("task_id")
    events.add_argument("--after", type=int, default=0)
    events.add_argument("--tail", type=int)
    events.add_argument("--kind", action="append")
    control = commands.add_parser("control")
    control.add_argument("task_id")
    control.add_argument("action", choices=("pause", "resume", "cancel"))
    control.add_argument("--budget", metavar="JSON_FILE")
    measure = commands.add_parser("measure")
    measure.add_argument("task_id")
    measure.add_argument("--role", choices=("candidate", "baseline"), default="candidate")
    measure.add_argument("--scope", default="acceptance")
    measure.add_argument("--evaluation-id")
    candidate = commands.add_parser("submit-candidate")
    candidate.add_argument("task_id")
    candidate.add_argument("evaluation_id")
    export = commands.add_parser("export")
    export.add_argument("task_id")
    export.add_argument("candidate_id")
    export.add_argument("destination")
    feedback = commands.add_parser("feedback")
    feedback.add_argument("task_id")
    feedback.add_argument("candidate_id")
    feedback.add_argument("json_file")
    args = parser.parse_args(argv)
    try:
        service = TaskService(args.root)
        if args.command == "submit":
            result = service.submit(args.spec, idempotency_key=args.key, start=not args.no_start)
        elif args.command == "work":
            from .worker import run
            run(args.root, args.task_id)
            result = service.status(args.task_id)
        elif args.command == "results":
            result = service.results(args.task_id, summary=args.summary, top=args.top,
                                     evaluation_id=args.evaluation_id, candidate_id=args.candidate_id)
        elif args.command == "events":
            result = service.events(args.task_id, after=args.after, tail=args.tail, kind=args.kind)
        elif args.command == "control":
            result = service.control(args.task_id, args.action,
                                     budget=json.loads(Path(args.budget).read_text()) if args.budget else None)
        elif args.command == "measure":
            record = service.measure(args.task_id, role=args.role, scope=args.scope, evaluation_id=args.evaluation_id)
            result = {key: record[key] for key in ("id", "candidate_id", "revision", "scope", "state", "job_id", "assessment")}
        elif args.command == "submit-candidate":
            result = service.submit_candidate(args.task_id, args.evaluation_id)
        elif args.command == "export":
            result = service.export(args.task_id, args.candidate_id, args.destination)
        elif args.command == "feedback":
            service.feedback(args.task_id, args.candidate_id, json.loads(Path(args.json_file).read_text()))
            result = {"recorded": True}
        else:
            result = getattr(service, args.command)(args.task_id)
        print(document(result))
        return 0
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(document({"error": type(error).__name__, "message": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

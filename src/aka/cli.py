"""Commands for submitting tasks and running task-bound experiments."""
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("usage: aka {results,events,case,execution,measure,cancel,submit-candidate,task} [ARGS ...]")
        return 0
    try:
        return _dispatch(args[0], args[1:])
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        from .light.tasks.content import document
        print(document({"error": type(error).__name__, "message": str(error)}), file=sys.stderr)
        return 1


def _dispatch(name, args):
    if name in ("results", "events", "measure", "cancel", "submit-candidate"):
        from .light.tasks.cli import bound_command
        return bound_command(name, args)
    if name == "task":
        from .light.tasks.cli import main as command
    elif name == "execution":
        from .light.execution.command_cli import main as command
    elif name == "case":
        from .light.tasks.case_cli import main as command
    else:
        print(f"Unknown AKA command: {name}", file=sys.stderr)
        return 2
    return command(args)

"""Submit and reconnect to contract-bound optimization tasks."""
from pkgutil import extend_path

# Task commands ship only this initializer and bench.py. Keep an installed
# SDK's other submodules importable alongside the frozen timing helper.
__path__ = extend_path(__path__, __name__)
__version__ = "0.2.1"


def submit(**request):
    """Submit an optimization request using the installed task implementation."""
    from aka.light.tasks.api import submit as implementation
    return implementation(**request)


def job(task_id, *, root=None):
    """Reconnect to an existing optimization job."""
    from aka.light.tasks.api import Job
    return Job(task_id, root)

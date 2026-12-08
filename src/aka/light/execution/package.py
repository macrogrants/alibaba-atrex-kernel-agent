"""JSON transport for one source package, including binary resources."""
from __future__ import annotations
import base64
from importlib.resources import files as package_files
from pathlib import PurePosixPath


def with_bench(request):
    """Freeze the GPU helper separately from the caller's source and CAS inputs."""
    directory = ".aka-runtime"
    if any(PurePosixPath(name).parts[:1] == (directory,) for name in request["files"]):
        raise ValueError(f"{directory} is reserved for the AKA runtime")
    package = package_files("aka")
    runtime = {
        f"{directory}/aka/{name}": package.joinpath(name).read_text(encoding="utf-8")
        for name in ("__init__.py", "bench.py", "hardware.py")
    }
    return {**request, "runtime_files": runtime, "runtime_path": directory}


def encode_files(files):
    result = {}
    for name, data in files.items():
        try:
            result[name] = data.decode("utf-8")
        except UnicodeDecodeError:
            result[name] = {"base64": base64.b64encode(data).decode("ascii")}
    return result


def decode_files(files):
    return {name: value.encode("utf-8") if isinstance(value, str)
            else base64.b64decode(value["base64"], validate=True)
            for name, value in files.items()}

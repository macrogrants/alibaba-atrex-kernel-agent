"""Auto-cache and expose version-matched DSL source repositories from env.sources.

When Agate's environment probe reports ``observed.sources`` (for example
``tilelang-for-sail @ 0.1.12+v0.2.0`` on PPU), Light can shallow-clone the
version-matched repository once into a local host cache and mount it read-only
under ``references/<project>/`` so the Agent reads authoritative API signatures
and examples locally instead of spending GPU jobs probing installed packages.

All network/git operations are strictly fail-open: if offline, unauthenticated,
or git is unavailable, startup logs a concise note and continues without
blocking the Campaign.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

from aka.task.source.inspection import framework_key

DSL_SOURCE_MARKER = ".aka-dsl-source.json"
DEFAULT_CLONE_TIMEOUT_S = 90

_FRAMEWORK_SOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    "tilelang": ("tilelang", "tilelangforsail"),
    "flydsl": ("flydsl",),
    "cutedsl": ("cutedsl", "cutlass", "nvidiacutlassdsl"),
    "triton": ("triton",),
}


def _norm_token(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _safe_name(value: str, fallback: str = "dsl-source") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "-", value.strip()).strip(".-")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def dsl_source_cache_root(env: Mapping[str, str] | None = None) -> Path:
    """Return the local host directory used to cache shallow DSL source clones."""
    values = env if env is not None else os.environ
    explicit = (values.get("AKA_DSL_SOURCE_CACHE_DIR") or "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    xdg = (values.get("XDG_CACHE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "aka" / "dsl-sources").resolve()


def auto_cache_enabled(env: Mapping[str, str] | None = None) -> bool:
    values = env if env is not None else os.environ
    raw = (values.get("AKA_AUTO_CACHE_DSL_SOURCES") or "1").strip().casefold()
    return raw not in {"0", "false", "no", "off"}


def match_dsl_source(
    observed_sources: object,
    framework: str,
) -> tuple[str, dict[str, object]] | None:
    """Select the ``observed.sources`` entry matching ``framework``, if any."""
    if not isinstance(observed_sources, Mapping):
        return None
    fw_key = framework_key(framework)
    if not fw_key:
        return None
    aliases = set(_FRAMEWORK_SOURCE_ALIASES.get(fw_key, (fw_key,)))
    aliases.add(fw_key)
    for key, raw_entry in observed_sources.items():
        if not isinstance(raw_entry, Mapping):
            continue
        candidates = {
            _norm_token(key),
            _norm_token(raw_entry.get("package")),
            _norm_token(raw_entry.get("project")),
        }
        if aliases.intersection(candidates):
            return str(key), dict(raw_entry)
    return None


def clone_url_candidates(url: str) -> tuple[str, ...]:
    """Derive ordered non-interactive git clone URLs from a repository/tree URL."""
    raw = (url or "").strip()
    if not raw:
        return ()
    if raw.startswith(("git@", "ssh://")):
        return (raw,)
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return ()
    host = parsed.hostname
    port = f":{parsed.port}" if parsed.port else ""
    path = parsed.path.strip("/")
    for marker in ("/-/tree/", "/-/blob/", "/tree/", "/blob/"):
        if marker in path:
            path = path.split(marker, 1)[0]
            break
    if path.endswith(".git"):
        path = path[:-4]
    path = path.strip("/")
    if not path or "/" not in path:
        return ()

    https_url = f"{parsed.scheme}://{host}{port}/{path}.git"
    candidates: list[str] = [https_url]
    if host.casefold() == "code.alibaba-inc.com":
        # Alibaba internal code hosting exposes browse URLs on code.alibaba-inc.com
        # while developer SSH keys authenticate against gitlab.alibaba-inc.com.
        candidates.append(f"git@gitlab.alibaba-inc.com:{path}.git")
        candidates.append(f"git@code.alibaba-inc.com:{path}.git")
    elif not parsed.port:
        candidates.append(f"git@{host}:{path}.git")
    return tuple(dict.fromkeys(candidates))


def _ref_candidates(ref: str) -> tuple[str, ...]:
    cleaned = ref.strip()
    if not cleaned:
        return ()
    variants = [cleaned]
    if cleaned.startswith("v") and len(cleaned) > 1:
        variants.append(cleaned[1:])
    elif cleaned[0].isdigit():
        variants.append("v" + cleaned)
    return tuple(dict.fromkeys(variants))


def _write_marker(target: Path, payload: dict[str, object]) -> None:
    (target / DSL_SOURCE_MARKER).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_dsl_source_metadata(directory: Path) -> dict[str, object] | None:
    """Return marker metadata if ``directory`` is an auto-cached DSL source."""
    marker = Path(directory) / DSL_SOURCE_MARKER
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def ensure_cached_dsl_source(
    source_key: str,
    entry: Mapping[str, object],
    *,
    cache_root: Path | None = None,
    timeout_s: int = DEFAULT_CLONE_TIMEOUT_S,
    runner=subprocess.run,
) -> tuple[str, Path] | None:
    """Ensure ``entry`` is shallow-cloned in the local cache and return ``(mount_name, path)``."""
    url = str(entry.get("url") or "").strip()
    ref = str(entry.get("ref") or entry.get("version") or "").strip()
    if not url or not ref:
        return None
    project = str(entry.get("project") or entry.get("package") or source_key).strip()
    mount_name = _safe_name(project, fallback=_safe_name(source_key))
    safe_ref = _safe_name(ref, fallback="ref")
    root = (cache_root or dsl_source_cache_root()).expanduser().resolve()
    target = root / mount_name / safe_ref
    if target.is_dir() and (target / DSL_SOURCE_MARKER).is_file():
        return mount_name, target

    urls = clone_url_candidates(url)
    refs = _ref_candidates(ref)
    if not urls or not refs:
        return None
    if shutil.which("git") is None:
        return None

    target.parent.mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "true",
    }
    last_error = ""
    for clone_url in urls:
        for ref_candidate in refs:
            stage = Path(tempfile.mkdtemp(prefix=f".{safe_ref}.", dir=target.parent))
            try:
                completed = runner(
                    [
                        "git",
                        "clone",
                        "--depth",
                        "1",
                        "--branch",
                        ref_candidate,
                        "--single-branch",
                        "--no-tags",
                        clone_url,
                        str(stage),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=git_env,
                    timeout=timeout_s,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                shutil.rmtree(stage, ignore_errors=True)
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if completed.returncode != 0:
                shutil.rmtree(stage, ignore_errors=True)
                raw_err = (completed.stderr or completed.stdout or "").strip()
                detail = raw_err.splitlines()
                last_error = detail[-1] if detail else f"git exited {completed.returncode}"
                # Auth/transport failures apply to every ref on this URL; move
                # immediately to the next clone URL candidate.
                lowered = raw_err.casefold()
                if any(
                    token in lowered
                    for token in (
                        "could not read username",
                        "authentication failed",
                        "permission denied",
                        "could not resolve host",
                        "connection refused",
                    )
                ):
                    break
                continue

            shutil.rmtree(stage / ".git", ignore_errors=True)
            examples = entry.get("examples")
            example_list = (
                [str(item) for item in examples if isinstance(item, str) and item.strip()]
                if isinstance(examples, (list, tuple))
                else []
            )
            _write_marker(
                stage,
                {
                    "mount_name": mount_name,
                    "source_key": source_key,
                    "package": str(entry.get("package") or source_key),
                    "project": project,
                    "ref": ref,
                    "resolved_ref": ref_candidate,
                    "version": str(entry.get("version") or ref),
                    "url": url,
                    "clone_url": clone_url,
                    "examples": example_list,
                },
            )
            try:
                os.replace(stage, target)
            except OSError:
                shutil.rmtree(stage, ignore_errors=True)
                if target.is_dir() and (target / DSL_SOURCE_MARKER).is_file():
                    return mount_name, target
                return None
            return mount_name, target

    print(
        f"[startup] skipped DSL source cache for {mount_name}@{ref}: {last_error or 'clone failed'}",
        file=sys.stderr,
        flush=True,
    )
    return None


def resolve_dsl_reference_paths(
    snapshot,
    framework: str,
    existing_paths: tuple[tuple[str, str], ...] = (),
    *,
    env: Mapping[str, str] | None = None,
    cache_root: Path | None = None,
    runner=subprocess.run,
) -> tuple[tuple[str, str], ...]:
    """Return additional ``(mount_name, abs_dir)`` pairs from ``snapshot.observed['sources']``."""
    if not auto_cache_enabled(env):
        return ()
    observed = getattr(snapshot, "observed", None)
    if not isinstance(observed, Mapping):
        return ()
    matched = match_dsl_source(observed.get("sources"), framework)
    if matched is None:
        return ()
    source_key, entry = matched
    existing_names = {name for name, _ in existing_paths}
    project = str(entry.get("project") or entry.get("package") or source_key).strip()
    mount_name = _safe_name(project, fallback=_safe_name(source_key))
    if mount_name in existing_names:
        return ()
    try:
        cached = ensure_cached_dsl_source(
            source_key,
            entry,
            cache_root=cache_root or dsl_source_cache_root(env),
            runner=runner,
        )
    except Exception as exc:  # noqa: BLE001 - startup source caching is strictly fail-open
        print(
            f"[startup] skipped DSL source cache for {mount_name}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return ()
    if cached is None:
        return ()
    name, path = cached
    if name in existing_names or not path.is_dir():
        return ()
    print(
        f"[startup] mounted DSL source reference: references/{name}/ -> {path}",
        flush=True,
    )
    return ((name, str(path)),)

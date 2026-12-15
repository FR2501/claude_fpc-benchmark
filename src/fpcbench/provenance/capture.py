"""Capture code, environment and build provenance."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

import fpcbench
from fpcbench.hashing import canonical_json, sha256_bytes, sha256_file


class DirtyWorkingTree(RuntimeError):
    pass


# --------------------------------------------------------------------- code


@dataclass(frozen=True)
class CodeVersion:
    package: str
    version: str | None
    git_commit: str
    git_branch: str | None
    is_dirty: bool
    diff: str | None
    untracked: list[str]

    @property
    def code_id(self) -> str:
        return sha256_bytes(
            canonical_json([self.git_commit, self.diff or "", sorted(self.untracked)]).encode()
        )


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def default_repo_root() -> Path:
    """The git checkout containing the fpcbench package (editable install)."""
    return Path(fpcbench.__file__).resolve().parent


def capture_code_version(repo: str | Path | None = None, *, allow_dirty: bool = False) -> CodeVersion:
    """Record HEAD, branch, and (if dirty) the full diff against HEAD.

    Raises :class:`DirtyWorkingTree` for uncommitted changes unless
    ``allow_dirty``; with it, the diff is stored so the run can be rebuilt.
    Untracked files are listed but not stored.
    """
    cwd = Path(repo) if repo is not None else default_repo_root()
    try:
        top = Path(_git(["rev-parse", "--show-toplevel"], cwd).strip())
        commit = _git(["rev-parse", "HEAD"], top).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError(f"cannot read git state of {cwd}: not a git checkout with commits?") from e
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], top).strip() or None
    status = _git(["status", "--porcelain", "--untracked-files=all"], top)
    untracked = [ln[3:] for ln in status.splitlines() if ln.startswith("??")]
    modified = [ln for ln in status.splitlines() if not ln.startswith("??")]
    diff = _git(["diff", "HEAD", "--binary"], top) if modified else None
    dirty = bool(modified or untracked)
    if dirty and not allow_dirty:
        raise DirtyWorkingTree(
            f"uncommitted changes in {top}; commit them or pass allow_dirty=True (--allow-dirty)"
        )
    return CodeVersion(
        package="fpcbench",
        version=fpcbench.__version__,
        git_commit=commit,
        git_branch=branch,
        is_dirty=dirty,
        diff=diff,
        untracked=untracked,
    )


# --------------------------------------------------------------------- environment


@dataclass(frozen=True)
class Environment:
    hostname: str | None
    os: str | None
    kernel: str | None
    cpu_model: str | None
    cpu_flags: str | None
    n_cores: int | None
    mem_bytes: int | None
    gpu: str | None
    python_version: str
    numpy_version: str
    pip_freeze: str | None
    spack_lock_sha256: str | None
    details: dict[str, Any]

    @property
    def env_id(self) -> str:
        return sha256_bytes(canonical_json(asdict(self)).encode())


def _cpuinfo() -> tuple[str | None, str | None]:
    model = flags = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                k = k.strip()
                if k == "model name" and model is None:
                    model = v.strip()
                elif k == "flags" and flags is None:
                    flags = " ".join(sorted(v.split()))
                if model and flags:
                    break
    except OSError:
        pass
    return model or platform.processor() or None, flags


def _mem_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _gpu() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _pip_freeze() -> str | None:
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, timeout=120
        )
        return out.stdout if out.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _spack_lock_path() -> Path | None:
    """spack.lock of the active Spack environment, or of the one named in
    ``FPCBENCH_SPACK_ENV`` (set by scripts/setup-spack-env.sh in the venv)."""
    for var in ("SPACK_ENV", "FPCBENCH_SPACK_ENV"):
        env = os.environ.get(var)
        if env and (Path(env) / "spack.lock").is_file():
            return Path(env) / "spack.lock"
    return None


#: Environment variables that can change results or timings; recorded if set.
RELEVANT_ENV_VARS = (
    "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "SPACK_ENV", "FPCBENCH_SPACK_ENV", "LD_LIBRARY_PATH",
)


def capture_environment(*, pip_freeze: bool = True, extra: dict[str, Any] | None = None) -> Environment:
    """Machine and software environment. Thread counts and similar settings are
    recorded here and kept out of config hashes."""
    model, flags = _cpuinfo()
    uname = platform.uname()
    details: dict[str, Any] = {
        "env_vars": {k: os.environ[k] for k in RELEVANT_ENV_VARS if k in os.environ},
        "python_implementation": platform.python_implementation(),
        "machine": uname.machine,
    }
    try:
        details["affinity"] = sorted(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux
        pass
    lock = _spack_lock_path()
    if lock is not None:
        # The full lock pins every compiler and library; stored once per environment row.
        details["spack_lock_path"] = str(lock)
        details["spack_lock"] = lock.read_text()
    if extra:
        details.update(extra)
    return Environment(
        hostname=socket.gethostname(),
        os=_os_name(uname.system),
        kernel=uname.release,
        cpu_model=model,
        cpu_flags=flags,
        n_cores=os.cpu_count(),
        mem_bytes=_mem_bytes(),
        gpu=_gpu(),
        python_version=sys.version,
        numpy_version=np.__version__,
        pip_freeze=_pip_freeze() if pip_freeze else None,
        spack_lock_sha256=sha256_file(lock) if lock is not None else None,
        details=details,
    )


def _os_name(system: str) -> str:
    try:
        pretty = platform.freedesktop_os_release().get("PRETTY_NAME")
    except (OSError, AttributeError):
        pretty = None
    return f"{system} ({pretty})" if pretty else system


# --------------------------------------------------------------------- build


@dataclass(frozen=True)
class Build:
    backend: str
    compressor_id: str
    version: str | None = None
    version_tuple: list[int] | None = None
    libpressio_ver: str | None = None
    compile_config: dict[str, Any] | None = None
    libraries: dict[str, Any] | None = None

    @property
    def build_id(self) -> str:
        return sha256_bytes(canonical_json(asdict(self)).encode())


def build_for(compressor: Any) -> Build:
    """Derive the build record from a compressor's ``versions()``."""
    v = dict(compressor.versions())
    cfg = compressor.config()
    if cfg.get("component") == "pressio":
        pv = v.get("pressio_versions", {})
        version = next((str(val) for k, val in pv.items() if k.endswith(":version")), None)

        def _num(suffix: str) -> int | None:
            val = next((val for k, val in pv.items() if k.endswith(suffix)), None)
            return int(val) if val is not None else None

        parts = [_num(":version_epoch"), _num(":version_major"), _num(":version_minor"), _num(":version_patch")]
        return Build(
            backend="libpressio",
            compressor_id=cfg["compressor_id"],
            version=version,
            version_tuple=parts if any(p is not None for p in parts) else None,
            libpressio_ver=v.get("libpressio"),
            compile_config=_jsonable(v.get("compile_config")),
            libraries=v.get("libraries"),
        )
    backend = v.pop("backend", "reference")
    return Build(
        backend=f"python:{backend}",
        compressor_id="pqe",
        version=v.get("fpcbench"),
        libraries={k: val for k, val in v.items() if k != "fpcbench"},
    )


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str)) if obj is not None else None

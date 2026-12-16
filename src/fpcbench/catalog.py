"""Dataset catalogs (SDRBench): manifest, download, checksum verification.

A catalog is a YAML manifest (archives, field files, dtypes, shapes) plus a
checksum file in ``sha256sum`` format, both under ``datasets/`` in the repo.
Field files live under a data root (``$FPCBENCH_DATA``, default ``./data``)
as ``<data root>/<catalog>/<dataset>/<file>``; downloaded archives under
``<data root>/<catalog>/archives/``. Checksum paths are relative to
``<data root>/<catalog>``, so ``cd data/sdrbench && sha256sum -c
../../datasets/sdrbench.sha256`` also works.

Checksums are trust-on-first-use: the first ``fetch`` records the SHA-256 of
the archive and of every extracted field file; every later fetch, ``verify``
and experiment run that references a field checks against them and refuses
a mismatch. Commit the checksum file so other machines verify against yours.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import yaml

from fpcbench.hashing import sha256_file

_CHUNK = 1 << 20


class ChecksumMismatch(RuntimeError):
    pass


def catalog_dir() -> Path:
    env = os.environ.get("FPCBENCH_CATALOGS")
    if env:
        return Path(env)
    # src/fpcbench/catalog.py -> repo root (editable install / checkout)
    return Path(__file__).resolve().parents[2] / "datasets"


def data_root() -> Path:
    return Path(os.environ.get("FPCBENCH_DATA", "data"))


@dataclass(frozen=True)
class FieldEntry:
    catalog: str
    dataset: str
    name: str
    file: str
    dtype: str
    shape: tuple[int, ...]
    archive_url: str
    #: netCDF only: variable name, optional [start, stop] per source dimension
    variable: str | None = None
    index: tuple[tuple[int, int], ...] | None = None

    @property
    def ref(self) -> str:
        return f"{self.catalog}:{self.dataset}/{self.name}"

    @property
    def relpath(self) -> str:
        """Path relative to the catalog's data directory (and in the checksum file)."""
        return f"{self.dataset}/{self.file}"

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize


class Catalog:
    def __init__(self, manifest: Path, checksums: Path | None = None):
        self.manifest_path = Path(manifest)
        doc = yaml.safe_load(self.manifest_path.read_text())
        self.name: str = doc["catalog"]
        self.checksum_path = Path(checksums) if checksums else self.manifest_path.with_suffix(".sha256")
        self.datasets: dict[str, dict] = doc["datasets"]
        self.fields: dict[str, FieldEntry] = {}
        for ds, d in self.datasets.items():
            fmt = d.get("format", "tar")
            if fmt not in ("tar", "netcdf3"):
                raise ValueError(f"{ds}: unknown format {fmt!r}")
            for fname, f in d["fields"].items():
                if fmt == "netcdf3":
                    # {variable, index: [[a, b], ...]}; written as <name>.<f32|f64> after unpacking
                    ext = "f64" if d["dtype"] == "float64" else "f32"
                    e = FieldEntry(
                        catalog=self.name, dataset=ds, name=fname, file=f"{fname}.{ext}", dtype=d["dtype"],
                        shape=tuple(int(n) for n in f.get("shape", d["shape"])), archive_url=d["archive"],
                        variable=f["variable"],
                        index=tuple(tuple(int(v) for v in p) for p in f["index"]) if f.get("index") else None,
                    )
                else:
                    e = FieldEntry(
                        catalog=self.name, dataset=ds, name=fname, file=f, dtype=d["dtype"],
                        shape=tuple(int(n) for n in d["shape"]), archive_url=d["archive"],
                    )
                self.fields[f"{ds}/{fname}"] = e
        self.checksums = read_checksums(self.checksum_path)

    @classmethod
    def load(cls, name: str = "sdrbench", directory: Path | None = None) -> "Catalog":
        d = directory or catalog_dir()
        return cls(d / f"{name}.yaml")

    # -- lookup --------------------------------------------------------------
    def field(self, key: str) -> FieldEntry:
        try:
            return self.fields[key]
        except KeyError:
            raise KeyError(f"{self.name}: no field {key!r}; known datasets: {sorted(self.datasets)}") from None

    def dataset_fields(self, dataset: str, names: Iterable[str] | None = None) -> list[FieldEntry]:
        if dataset not in self.datasets:
            raise KeyError(f"{self.name}: no dataset {dataset!r}; known: {sorted(self.datasets)}")
        wanted = list(names) if names else list(self.datasets[dataset]["fields"])
        return [self.field(f"{dataset}/{n}") for n in wanted]

    def local_dir(self, root: Path | None = None) -> Path:
        return (root or data_root()) / self.name

    def path(self, e: FieldEntry, root: Path | None = None) -> Path:
        return self.local_dir(root) / e.relpath

    @staticmethod
    def archive_relpath(url: str) -> str:
        return "archives/" + url.rsplit("/", 1)[-1]

    # -- checksums -----------------------------------------------------------
    def expected(self, relpath: str) -> str | None:
        return self.checksums.get(relpath)

    def check_or_record(self, relpath: str, actual: str, *, record: bool = True) -> str:
        """Compare against the recorded checksum; record it if there is none.
        Returns 'verified' or 'recorded' (or 'unrecorded' when ``record`` is false)."""
        exp = self.checksums.get(relpath)
        if exp is not None:
            if exp != actual:
                raise ChecksumMismatch(
                    f"{relpath}: sha256 {actual} does not match the recorded {exp} "
                    f"({self.checksum_path})"
                )
            return "verified"
        if not record:
            return "unrecorded"
        self.checksums[relpath] = actual
        write_checksums(self.checksum_path, self.checksums)
        return "recorded"

    # -- fetch / verify --------------------------------------------------------
    def fetch(
        self,
        dataset: str,
        names: Iterable[str] | None = None,
        *,
        root: Path | None = None,
        keep_archive: bool = False,
        log: Callable[[str], None] = print,
        opener: Callable[[str], object] | None = None,
    ) -> list[Path]:
        """Download a dataset's archive (if needed), extract the requested fields,
        and verify or record checksums of the archive and of each field file."""
        entries = self.dataset_fields(dataset, names)
        local = self.local_dir(root)
        todo = []
        for e in entries:
            p = local / e.relpath
            if p.exists():
                status = self.check_or_record(e.relpath, sha256_file(p))
                log(f"{e.ref}: present, checksum {status}")
            else:
                todo.append(e)
        if not todo:
            return [local / e.relpath for e in entries]

        url = self.datasets[dataset]["archive"]
        arel = self.archive_relpath(url)
        apath = local / arel
        if apath.exists():
            asha = sha256_file(apath)
            log(f"{arel}: using existing download")
        else:
            log(f"{arel}: downloading {url} ({self.datasets[dataset].get('archive_size_note', 'size unknown')})")
            asha = download(url, apath, opener=opener, log=log)
        status = self.check_or_record(arel, asha)
        log(f"{arel}: sha256 {asha} {status}")

        if self.datasets[dataset].get("format") == "netcdf3":
            extract_netcdf(apath, [(e, local / e.relpath) for e in todo], log=log)
        else:
            extract_members(apath, {e.file: local / e.relpath for e in todo}, log=log)
        for e in todo:
            p = local / e.relpath
            size = p.stat().st_size
            if size != e.nbytes:
                raise ValueError(f"{e.ref}: {size} bytes, expected {e.nbytes} for {e.dtype}{list(e.shape)}")
            status = self.check_or_record(e.relpath, sha256_file(p))
            log(f"{e.ref}: extracted, checksum {status}")
        if not keep_archive:
            apath.unlink()
            log(f"{arel}: removed (its checksum stays recorded; pass --keep-archive to keep it)")
        return [local / e.relpath for e in entries]

    def verify(self, *, root: Path | None = None, log: Callable[[str], None] = print) -> dict[str, str]:
        """Check every present field file. Returns {ref: status}, status in
        verified / unrecorded / missing / MISMATCH / WRONG SIZE."""
        out = {}
        for key, e in self.fields.items():
            p = self.path(e, root)
            if not p.exists():
                out[e.ref] = "missing"
                continue
            if p.stat().st_size != e.nbytes:
                out[e.ref] = "WRONG SIZE"
            else:
                exp = self.expected(e.relpath)
                if exp is None:
                    out[e.ref] = "unrecorded"
                else:
                    out[e.ref] = "verified" if sha256_file(p) == exp else "MISMATCH"
            log(f"{e.ref}: {out[e.ref]}")
        return out


def resolve_ref(ref: str, *, root: Path | None = None) -> tuple[FieldEntry, Path, str | None]:
    """``"sdrbench:Hurricane-ISABEL/Pf48"`` -> (entry, local path, expected sha256)."""
    if ":" not in ref:
        raise ValueError(f"dataset ref {ref!r} must look like '<catalog>:<dataset>/<field>'")
    cat_name, key = ref.split(":", 1)
    cat = Catalog.load(cat_name)
    e = cat.field(key)
    return e, cat.path(e, root), cat.expected(e.relpath)


# --------------------------------------------------------------------- helpers


def read_checksums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sha, rel = line.split(maxsplit=1)
        out[rel.lstrip("*")] = sha.lower()
    return out


def write_checksums(path: Path, sums: dict[str, str]) -> None:
    text = "".join(f"{sha}  {rel}\n" for rel, sha in sorted(sums.items()))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def download(url: str, dest: Path, *, opener=None, log: Callable[[str], None] = print) -> str:
    """Stream ``url`` to ``dest`` (atomically) and return its sha256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    fd, tmpname = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, (opener or urllib.request.urlopen)(url) as resp:
            total = int(resp.headers.get("Content-Length") or 0) if hasattr(resp, "headers") else 0
            done = 0
            next_report = 0.0
            while True:
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if total and done / total >= next_report:
                    log(f"  {done / 2**20:,.0f} / {total / 2**20:,.0f} MiB")
                    next_report += 0.1
        os.replace(tmpname, dest)
    except BaseException:
        if os.path.exists(tmpname):
            os.unlink(tmpname)
        raise
    return h.hexdigest()


def extract_members(archive: Path, wanted: dict[str, Path], *, log: Callable[[str], None] = print) -> None:
    """Extract regular files whose *basename* is in ``wanted`` to the given paths.

    Only file contents are copied, to paths we choose, so archive member names
    (absolute paths, ``..``, links) can never write outside the data root.
    """
    found: set[str] = set()
    with tarfile.open(archive, "r:*") as tf:
        names_seen = []
        for m in tf:
            base = m.name.rsplit("/", 1)[-1]
            names_seen.append(m.name)
            if not m.isfile() or base not in wanted or base in found:
                continue
            dest = wanted[base]
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            assert src is not None
            tmp = dest.with_suffix(dest.suffix + ".part")
            with src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, _CHUNK)
            tmp.replace(dest)
            found.add(base)
            log(f"  extracted {m.name}")
    missing = sorted(set(wanted) - found)
    if missing:
        sample = ", ".join(names_seen[:20])
        raise FileNotFoundError(
            f"{archive.name}: no member named {missing}. The manifest may be out of date; "
            f"the archive contains e.g.: {sample}"
        )


def extract_netcdf(path: Path, entries: list[tuple[FieldEntry, Path]], *, log: Callable[[str], None] = print) -> None:
    """Write netCDF-3 variables as raw little-endian files: unpack
    (``scale_factor``, ``add_offset``) in float64, crop to ``index``, reshape
    to the entry's shape, cast to its dtype. Needs scipy (``.[netcdf]``)."""
    try:
        from scipy.io import netcdf_file
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError("netCDF catalogs need scipy: pip install -e '.[netcdf]'") from e
    with netcdf_file(path, "r", mmap=False) as nc:
        for e, dest in entries:
            v = nc.variables[e.variable]
            x = np.asarray(v.data).astype(np.float64)
            x = x * float(getattr(v, "scale_factor", 1.0)) + float(getattr(v, "add_offset", 0.0))
            if e.index is not None:
                x = x[tuple(slice(a, b) for a, b in e.index)]
            x = np.ascontiguousarray(x.reshape(e.shape).astype(np.dtype(e.dtype).newbyteorder("<")))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            x.tofile(tmp)
            tmp.replace(dest)
            log(f"  wrote {e.variable}{list(x.shape)} -> {dest.name}")

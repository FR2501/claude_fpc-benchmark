"""Dataset catalogs (SDRBench, ...): manifest, download, checksum verification.

A catalog is a YAML manifest (archives, field files, dtypes, shapes) plus a
checksum file in ``sha256sum`` format, both under ``datasets/`` in the repo.
Field files live under a data root (``$FPCBENCH_DATA``, default ``./data``)
as ``<data root>/<catalog>/<dataset>/<file>``; downloaded archives under
``<data root>/<catalog>/archives/``. Checksum paths are relative to
``<data root>/<catalog>``, so ``cd data/sdrbench && sha256sum -c
../../datasets/sdrbench.sha256`` also works.

Checksums are trust-on-first-use where nothing better is known: the first
``fetch`` records the SHA-256 of the archive and of every extracted field file;
every later fetch, ``verify`` and experiment run that references a field checks
against them and refuses a mismatch. Commit the checksum file so other machines
verify against yours. Where the provider publishes checksums (the SDRBench
Hugging Face mirror does, per file), they are pinned in the checksum file up
front and the first fetch already verifies.

Manifest format (per dataset)::

    archive: <url>            # tar(.gz) or zip, a netCDF-3 file, or the raw field file itself
    format: tar | zip | netcdf3 | raw | npy   # default tar
    archive_md5: <hex>        # optional provider checksums, checked after download
    archive_sha512: <hex>     #   (archive_sha256 is not used: sha256 lives in <catalog>.sha256)
    base_url: <url>           # format npy: per-field files at <base_url>/<file>
    hf: {repo: sdrbench/nyx, revision: <commit>, folder: 512x512x512}
                              # optional per-file mirror; `fetch` prefers it
    kind: grid                # see KINDS; fields may override
    dtype: float32            # default for fields
    shape: [512, 512, 512]    # default for fields, C order
    fields:
      name: file.f32                       # archive member (by basename) = local file
      other: {file: x.f32, dtype: uint16, shape: [10, 4], kind: aux}
      part: {file: stack.d64, file_shape: [11, 500, 500, 500], component: 3}
      tr:   {file: a.f32, file_shape: [115, 69, 69, 288], transpose: [3, 0, 1, 2]}

``component`` / ``transpose`` derive the field from a stored file (a slab of
the first axis, or a transposed copy); the stored file is then a *source*
(checksum key ``sources/<dataset>/<file>``) and the field is written as
``<name>.<f32|f64|...>``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import yaml

from fpcbench.hashing import sha256_file

_CHUNK = 1 << 20
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
HF_BASE = "https://huggingface.co/datasets"

#: what a field is, so experiments can filter (``Catalog.fields_of_kind``):
KINDS = {
    "grid": "values on a regular grid (space and/or time); neighbours are meaningful",
    "series": "1D signal ordered in time or along one coordinate",
    "particle": "per-particle attribute in storage order; index order is not spatial",
    "trajectory": "time x particle; only the time axis is ordered",
    "mesh": "values on an unstructured mesh (node order from the mesh generator)",
    "list": "1D list of values without a neighbour structure (e.g. integral tables, message traces)",
    "table": "rows x columns of a table: columns are different quantities, row order is storage order",
    "aux": "auxiliary array (ids, coordinates, counts, peak lists): not a test input",
}
_EXT = {"float32": "f32", "float64": "f64", "uint16": "u16", "int32": "i32", "int64": "i64", "uint64": "u64"}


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
    kind: str = "grid"
    tags: tuple[str, ...] = ()
    #: stored file the field is derived from (archive member basename), if not ``file`` itself
    source: str | None = None
    file_shape: tuple[int, ...] | None = None
    component: int | None = None
    transpose: tuple[int, ...] | None = None
    #: URL of the stored file itself (Hugging Face mirror or ``base_url``), if any
    file_url: str | None = None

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

    @property
    def member(self) -> str:
        """Basename of the stored file in the archive / mirror."""
        return self.source or self.file

    @property
    def source_relpath(self) -> str | None:
        """Checksum key of the stored file for derived fields (None if the field is the stored file)."""
        return f"sources/{self.dataset}/{self.source}" if self.source else None

    @property
    def source_nbytes(self) -> int:
        shape = self.file_shape or self.shape
        return int(np.prod(shape)) * np.dtype(self.dtype).itemsize


class Catalog:
    def __init__(self, manifest: Path, checksums: Path | None = None):
        self.manifest_path = Path(manifest)
        doc = yaml.load(self.manifest_path.read_text(), Loader=_YAML_LOADER)
        self.name: str = doc["catalog"]
        self.checksum_path = Path(checksums) if checksums else self.manifest_path.with_suffix(".sha256")
        self.datasets: dict[str, dict] = doc["datasets"]
        self.fields: dict[str, FieldEntry] = {}
        for ds, d in self.datasets.items():
            fmt = d.get("format", "tar")
            if fmt not in ("tar", "zip", "netcdf3", "npy", "raw"):
                raise ValueError(f"{ds}: unknown format {fmt!r}")
            hf = d.get("hf")
            for fname, f in d["fields"].items():
                if not isinstance(f, dict):
                    f = {"file": f}
                dtype = f.get("dtype", d.get("dtype"))
                kind = f.get("kind", d.get("kind", "grid"))
                if kind not in KINDS:
                    raise ValueError(f"{ds}/{fname}: unknown kind {kind!r} (one of {sorted(KINDS)})")
                tags = tuple(d.get("tags", ())) + tuple(f.get("tags", ()))
                shape = tuple(int(n) for n in f.get("shape", d.get("shape") or ()))
                if not dtype or not shape:
                    raise ValueError(f"{ds}/{fname}: no dtype/shape (set them on the field or the dataset)")
                common = dict(catalog=self.name, dataset=ds, name=fname, dtype=dtype, shape=shape,
                              archive_url=d.get("archive") or d["base_url"], kind=kind, tags=tags)
                if fmt == "netcdf3":
                    # {variable, index: [[a, b], ...]}; written as <name>.<f32|f64> after unpacking
                    e = FieldEntry(
                        **common, file=f"{fname}.{_EXT[dtype]}", variable=f["variable"],
                        index=tuple(tuple(int(v) for v in p) for p in f["index"]) if f.get("index") else None,
                    )
                else:
                    derived = "component" in f or "transpose" in f or fmt == "npy"
                    member = f["file"]
                    file_url = None
                    if hf:
                        path = f.get("hf_path") or f"{hf['folder']}/{member}"
                        file_url = f"{HF_BASE}/{hf['repo']}/resolve/{hf['revision']}/{path}"
                    elif d.get("base_url"):
                        file_url = f"{d['base_url'].rstrip('/')}/{member}"
                    if fmt == "raw" and len(d["fields"]) != 1:
                        raise ValueError(f"{ds}: format raw means the archive URL is the one field file")
                    e = FieldEntry(
                        **common,
                        file=f"{fname}.{_EXT.get(dtype, 'bin')}" if derived else member,
                        source=member.rsplit("/", 1)[-1] if derived else None,
                        file_shape=tuple(int(n) for n in f["file_shape"]) if f.get("file_shape") else None,
                        component=int(f["component"]) if "component" in f else None,
                        transpose=tuple(int(a) for a in f["transpose"]) if f.get("transpose") else None,
                        file_url=file_url,
                    )
                    if derived and fmt != "npy":
                        _check_derivation(e)
                self.fields[f"{ds}/{fname}"] = e
        self.checksums = read_checksums(self.checksum_path)

    @classmethod
    def load(cls, name: str = "sdrbench", directory: Path | None = None) -> "Catalog":
        d = directory or catalog_dir()
        return cls(d / f"{name}.yaml")

    def fields_of_kind(self, *kinds: str, datasets: Iterable[str] | None = None,
                       float_only: bool = True) -> list[FieldEntry]:
        """Fields whose kind is one of ``kinds`` (all kinds if none given), optionally only
        in ``datasets``; ``float_only`` drops integer arrays."""
        want = set(datasets) if datasets is not None else None
        return [e for e in self.fields.values()
                if (not kinds or e.kind in kinds) and (want is None or e.dataset in want)
                and (not float_only or e.dtype in ("float32", "float64"))]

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
        source: str = "auto",
    ) -> list[Path]:
        """Download the requested fields of a dataset (if needed) and verify or record
        checksums of everything downloaded and of each field file.

        ``source``: ``archive`` downloads the provider's archive and extracts the
        fields; ``hf`` downloads only the needed files from the Hugging Face mirror
        (``hf:`` in the manifest); ``auto`` (default) uses the mirror when there is one.
        Archives and stored files that fields are derived from are deleted afterwards
        unless ``keep_archive``."""
        if source not in ("auto", "hf", "archive"):
            raise ValueError(f"source must be auto, hf or archive, not {source!r}")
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

        d = self.datasets[dataset]
        if source == "hf" and not d.get("hf"):
            raise ValueError(f"{dataset}: no Hugging Face mirror in the manifest; use source='archive'")
        fmt = d.get("format", "tar")
        if fmt == "raw":  # the archive URL is the field file itself
            e = todo[0]
            log(f"{e.ref}: downloading {d['archive']} ({d.get('archive_size_note', 'size unknown')})")
            sha = download(d["archive"], local / e.relpath, opener=opener, log=log, expect=_published(d))
            self._check_size(local / e.relpath, e.nbytes, e.ref)
            log(f"{e.ref}: sha256 {sha} {self.check_or_record(e.relpath, sha)}")
            return [local / e.relpath for e in entries]
        per_file = fmt == "npy" or (d.get("hf") and source in ("auto", "hf") and fmt != "netcdf3")
        stored = self._stored_files(dataset, todo, local)
        temporary: list[Path] = []
        if per_file:
            for member, (path, key, nbytes, url) in stored.items():
                if path.exists():
                    status = self.check_or_record(key, sha256_file(path))
                    log(f"{key}: present, checksum {status}")
                    continue
                log(f"{key}: downloading {url}" + (f" ({nbytes / 2**20:,.0f} MiB)" if nbytes else ""))
                sha = download(url, path, opener=opener, log=log)
                if nbytes is not None:
                    self._check_size(path, nbytes, key)
                log(f"{key}: sha256 {sha} {self.check_or_record(key, sha)}")
                if key.startswith("sources/"):
                    temporary.append(path)
        else:
            url = d["archive"]
            arel = self.archive_relpath(url)
            apath = local / arel
            if apath.exists():
                asha = sha256_file(apath)
                log(f"{arel}: using existing download")
            else:
                log(f"{arel}: downloading {url} ({d.get('archive_size_note', 'size unknown')})")
                asha = download(url, apath, opener=opener, log=log, expect=_published(d))
            status = self.check_or_record(arel, asha)
            log(f"{arel}: sha256 {asha} {status}")
            if d.get("format") == "netcdf3":
                extract_netcdf(apath, [(e, local / e.relpath) for e in todo], log=log)
            else:
                need = {m: v for m, v in stored.items() if not v[0].exists()}
                extract_members(apath, {m: v[0] for m, v in need.items()}, log=log)
                for member, (path, key, nbytes, _) in stored.items():
                    self._check_size(path, nbytes, key)
                    status = self.check_or_record(key, sha256_file(path))
                    if member in need:
                        log(f"{key}: extracted, checksum {status}")
                        if key.startswith("sources/"):
                            temporary.append(path)
            if not keep_archive:
                apath.unlink()
                log(f"{arel}: removed (its checksum stays recorded; pass --keep-archive to keep it)")
        for e in todo:
            p = local / e.relpath
            if e.source:
                derive(e, self._source_path(e, stored), p)
                log(f"{e.ref}: derived from {e.source}")
            self._check_size(p, e.nbytes, e.ref)
            status = self.check_or_record(e.relpath, sha256_file(p))
            if e.source or d.get("format") == "netcdf3":
                log(f"{e.ref}: checksum {status}")
        if not keep_archive:
            for p in temporary:
                p.unlink(missing_ok=True)
                log(f"{p.name}: removed (pass --keep-archive to keep stored files fields are derived from)")
        return [local / e.relpath for e in entries]

    def _stored_files(self, dataset: str, todo: list[FieldEntry], local: Path) -> dict[str, tuple]:
        """``{member: (local path, checksum key, bytes, mirror url)}`` of the stored files
        the fields in ``todo`` need. A derived field whose stored file is itself a field
        of the dataset reads that field's file instead of a separate copy."""
        if self.datasets[dataset].get("format") == "netcdf3":
            return {}
        plain = {e.file: e for e in self.dataset_fields(dataset) if not e.source}
        out: dict[str, tuple] = {}
        for e in todo:
            if not e.source:
                out[e.file] = (local / e.relpath, e.relpath, e.nbytes, e.file_url)
            elif e.source in plain:
                f = plain[e.source]
                out.setdefault(f.file, (local / f.relpath, f.relpath, f.nbytes, f.file_url))
            else:
                nbytes = None if self.datasets[dataset].get("format") == "npy" else e.source_nbytes  # npy: header
                out.setdefault(e.source, (local / e.source_relpath, e.source_relpath, nbytes, e.file_url))
        return out

    @staticmethod
    def _source_path(e: FieldEntry, stored: dict[str, tuple]) -> Path:
        return stored[e.source][0]

    @staticmethod
    def _check_size(path: Path, nbytes: int, what: str) -> None:
        size = path.stat().st_size
        if size != nbytes:
            raise ValueError(f"{what}: {size} bytes, expected {nbytes}")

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
    cat = _cached_catalog(cat_name)
    e = cat.field(key)
    if e.dtype not in ("float32", "float64"):
        raise ValueError(f"{ref}: {e.dtype} field (kind {e.kind}); only float32/float64 fields are compressor inputs")
    return e, cat.path(e, root), cat.expected(e.relpath)


_CACHE: dict[str, tuple[tuple, Catalog]] = {}


def _cached_catalog(name: str) -> Catalog:
    """Catalog.load, reused while neither the manifest nor the checksum file changed
    (resolving every field of a large experiment would re-parse the manifest each time)."""
    manifest = catalog_dir() / f"{name}.yaml"
    sums = manifest.with_suffix(".sha256")
    stamp = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in (manifest, sums)) + (str(manifest),)
    hit = _CACHE.get(name)
    if hit is None or hit[0] != stamp:
        hit = (stamp, Catalog(manifest))
        _CACHE[name] = hit
    return hit[1]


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


def download(url: str, dest: Path, *, opener=None, log: Callable[[str], None] = print,
             expect: dict[str, str] | None = None) -> str:
    """Stream ``url`` to ``dest`` (atomically) and return its sha256. ``expect``:
    ``{"md5"|"sha512"|...: hex}`` checksums the provider publishes; the download is
    refused if one differs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    extra = {algo: (hashlib.new(algo), want.lower()) for algo, want in (expect or {}).items() if want}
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
                for hx, _ in extra.values():
                    hx.update(chunk)
                done += len(chunk)
                if total and done / total >= next_report:
                    log(f"  {done / 2**20:,.0f} / {total / 2**20:,.0f} MiB")
                    next_report += 0.1
        for algo, (hx, want) in extra.items():
            if hx.hexdigest() != want:
                raise ChecksumMismatch(f"{url}: {algo} {hx.hexdigest()} does not match the published {want}")
        os.replace(tmpname, dest)
    except BaseException:
        if os.path.exists(tmpname):
            os.unlink(tmpname)
        raise
    return h.hexdigest()


def extract_members(archive: Path, wanted: dict[str, Path], *, log: Callable[[str], None] = print) -> None:
    """Extract regular files whose *basename* is in ``wanted`` to the given paths
    (tar, compressed or not, or zip).

    Only file contents are copied, to paths we choose, so archive member names
    (absolute paths, ``..``, links) can never write outside the data root.
    """
    found: set[str] = set()
    names_seen: list[str] = []

    def copy(name: str, src) -> None:
        dest = wanted[name.rsplit("/", 1)[-1]]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, _CHUNK)
        tmp.replace(dest)
        found.add(name.rsplit("/", 1)[-1])
        log(f"  extracted {name}")

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for zi in zf.infolist():
                base = zi.filename.rsplit("/", 1)[-1]
                names_seen.append(zi.filename)
                if zi.is_dir() or base not in wanted or base in found:
                    continue
                copy(zi.filename, zf.open(zi))
    else:
        with tarfile.open(archive, "r:*") as tf:
            for m in tf:
                base = m.name.rsplit("/", 1)[-1]
                names_seen.append(m.name)
                if not m.isfile() or base not in wanted or base in found:
                    continue
                src = tf.extractfile(m)
                assert src is not None
                copy(m.name, src)
    missing = sorted(set(wanted) - found)
    if missing:
        sample = ", ".join(names_seen[:20])
        raise FileNotFoundError(
            f"{archive.name}: no member named {missing}. The manifest may be out of date; "
            f"the archive contains e.g.: {sample}"
        )


def _published(d: dict) -> dict[str, str]:
    """Provider checksums of a dataset's archive: ``archive_md5``, ``archive_sha512``."""
    return {algo: d[f"archive_{algo}"] for algo in ("md5", "sha512") if d.get(f"archive_{algo}")}


def _check_derivation(e: FieldEntry) -> None:
    if e.file_shape is None:
        raise ValueError(f"{e.ref}: component/transpose need file_shape")
    shape = e.file_shape
    if e.component is not None:
        if not 0 <= e.component < shape[0]:
            raise ValueError(f"{e.ref}: component {e.component} out of range for {list(shape)}")
        shape = shape[1:]
    if e.transpose is not None:
        if sorted(e.transpose) != list(range(len(shape))):
            raise ValueError(f"{e.ref}: transpose {list(e.transpose)} is not a permutation of {len(shape)} axes")
        shape = tuple(shape[a] for a in e.transpose)
    if tuple(shape) != e.shape:
        raise ValueError(f"{e.ref}: shape {list(e.shape)} does not follow from file_shape {list(e.file_shape)}")


def derive(e: FieldEntry, src: Path, dest: Path) -> None:
    """Write field ``e`` from its stored file: component ``e.component`` of the first
    axis and/or the axes permuted by ``e.transpose``, as a C-order little-endian file."""
    if src.suffix == ".npy":
        x = np.load(src, mmap_mode="r", allow_pickle=False)
        if x.dtype.kind != np.dtype(e.dtype).kind or x.dtype.itemsize != np.dtype(e.dtype).itemsize \
                or x.shape != e.shape:
            raise ValueError(f"{e.ref}: {src.name} holds {x.dtype}{list(x.shape)}, manifest says {e.dtype}{list(e.shape)}")
        x = x.astype(np.dtype(e.dtype).newbyteorder("<"), copy=False)
    else:
        x = np.memmap(src, dtype=np.dtype(e.dtype).newbyteorder("<"), mode="r", shape=e.file_shape)
    if e.component is not None:
        x = x[e.component]
    if e.transpose is not None:
        x = x.transpose(e.transpose)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    np.ascontiguousarray(x).tofile(tmp)
    tmp.replace(dest)
    del x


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

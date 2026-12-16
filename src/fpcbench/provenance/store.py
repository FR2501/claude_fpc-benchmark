"""SQLite provenance store.

One writer per database file. On clusters, give each worker its own shard file
and combine them with :meth:`ProvenanceStore.merge`; content-addressed keys make
that merge idempotent (INSERT OR IGNORE).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from fpcbench.hashing import canonical_json, config_hash, sha256_array, sha256_file
from fpcbench.provenance.capture import Build, CodeVersion, Environment

SCHEMA_VERSION = "1"

#: Tables in dependency order (parents first), for merging.
TABLES = (
    "source_file",
    "field",
    "code_version",
    "build",
    "environment",
    "config",
    "pipeline_stage",
    "experiment",
    "run",
    "timing",
    "metric",
    "cache_key",
    "code_fingerprint",
    "run_cache",
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class ProvenanceStore:
    def __init__(self, path: str | Path, *, wal: bool = False):
        """Open (and create if needed) a store.

        ``wal=True`` enables WAL journaling; leave it off on NFS/Lustre, where
        WAL does not work.
        """
        self.path = Path(path)
        self.conn = sqlite3.connect(self.path, isolation_level=None)  # autocommit; explicit transactions
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if wal:
            self.conn.execute("PRAGMA journal_mode = WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        sql = resources.files("fpcbench.provenance").joinpath("schema.sql").read_text()
        self.conn.executescript(sql)  # idempotent (IF NOT EXISTS)
        with self.transaction():
            row = self.conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
            if row is None:
                self.conn.execute(
                    "INSERT INTO schema_meta(key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,)
                )
            elif row["value"] != SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path} has schema version {row['value']}, this code expects {SCHEMA_VERSION}"
                )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "ProvenanceStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def transaction(self):
        store = self

        class _Tx:
            def __enter__(self_inner):
                if not store.conn.in_transaction:
                    store.conn.execute("BEGIN")
                    self_inner.owner = True
                else:
                    self_inner.owner = False
                return store

            def __exit__(self_inner, et, ev, tb):
                if not self_inner.owner:
                    return False
                store.conn.execute("ROLLBACK" if et else "COMMIT")
                return False

        return _Tx()

    def _insert_ignore(self, table: str, row: Mapping[str, Any]) -> None:
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        self.conn.execute(f"INSERT OR IGNORE INTO {table} ({cols}) VALUES ({qs})", tuple(row.values()))

    # ----------------------------------------------------------------- inputs
    def add_source_file(
        self, path: str | Path, *, dataset: str | None = None, origin_url: str | None = None
    ) -> str:
        p = Path(path)
        sha = sha256_file(p)
        self._insert_ignore(
            "source_file",
            {
                "sha256": sha,
                "size_bytes": p.stat().st_size,
                "path": str(p.resolve()),
                "dataset": dataset,
                "origin_url": origin_url,
                "registered_at": utcnow(),
            },
        )
        return sha

    def add_field(
        self, x: np.ndarray, *, name: str, locator: str, source_sha256: str | None = None
    ) -> str:
        sha = sha256_array(x)
        finite = x[np.isfinite(x)]
        self._insert_ignore(
            "field",
            {
                "sha256": sha,
                "source_sha256": source_sha256,
                "locator": locator,
                "name": name,
                "dtype": np.dtype(x.dtype).name,
                "shape": json.dumps(list(x.shape)),
                "value_min": float(finite.min()) if finite.size else None,
                "value_max": float(finite.max()) if finite.size else None,
            },
        )
        return sha

    # ----------------------------------------------------------------- versions
    def add_code_version(self, cv: CodeVersion) -> str:
        cid = cv.code_id
        self._insert_ignore(
            "code_version",
            {
                "code_id": cid,
                "package": cv.package,
                "version": cv.version,
                "git_commit": cv.git_commit,
                "git_branch": cv.git_branch,
                "is_dirty": int(cv.is_dirty),
                "diff": cv.diff,
                "untracked": json.dumps(cv.untracked),
            },
        )
        return cid

    def add_environment(self, env: Environment) -> str:
        eid = env.env_id
        row = asdict(env)
        row["details"] = json.dumps(row["details"], sort_keys=True)
        self._insert_ignore("environment", {"env_id": eid, **row})
        return eid

    def add_build(self, b: Build) -> str:
        bid = b.build_id
        row = asdict(b)
        for k in ("version_tuple", "compile_config", "libraries"):
            row[k] = json.dumps(row[k], sort_keys=True) if row[k] is not None else None
        self._insert_ignore("build", {"build_id": bid, **row})
        return bid

    # ----------------------------------------------------------------- configs
    def add_config(self, resolved: Mapping[str, Any], component: str | None = None) -> str:
        h = config_hash(resolved)
        self._insert_ignore(
            "config",
            {
                "config_hash": h,
                "component": component or resolved.get("component") or resolved.get("type", "unknown"),
                "schema_version": int(resolved.get("schema_version", 1)),
                "canonical_json": canonical_json(resolved),
            },
        )
        return h

    def add_compressor_config(self, compressor: Any) -> str:
        """Store a compressor's resolved config, and for PQE pipelines each stage's."""
        with self.transaction():
            h = self.add_config(compressor.config())
            if h != compressor.config_hash():
                raise RuntimeError("compressor config hash does not match its stored config")
            stage_configs = getattr(compressor, "stage_configs", None)
            if stage_configs is not None:
                for pos, (slot, spec) in enumerate(stage_configs()):
                    sh = self.add_config(spec, component=spec.get("type"))
                    self._insert_ignore(
                        "pipeline_stage",
                        {"pipeline_hash": h, "position": pos, "slot": slot, "stage_hash": sh},
                    )
        return h

    # ----------------------------------------------------------------- experiments and runs
    def start_experiment(
        self,
        *,
        name: str,
        spec_yaml: str,
        spec_hash: str,
        code_id: str,
        env_id: str,
        command_line: str | None = None,
        experiment_id: str | None = None,
    ) -> str:
        eid = experiment_id or str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO experiment (experiment_id, name, spec_yaml, spec_hash, code_id, env_id, "
            "command_line, started_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (eid, name, spec_yaml, spec_hash, code_id, env_id, command_line, utcnow()),
        )
        return eid

    def finish_experiment(self, experiment_id: str) -> None:
        self.conn.execute(
            "UPDATE experiment SET finished_at = ? WHERE experiment_id = ?", (utcnow(), experiment_id)
        )

    def has_ok_run(
        self,
        *,
        experiment_id: str,
        field_sha256: str,
        config_hash: str,
        build_id: str,
        scope: str,
        eb_mode: str,
        eb_value: float,
        repeat: int,
        stage_pos: int = -1,
    ) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM run WHERE experiment_id=? AND field_sha256=? AND config_hash=? AND build_id=? "
            "AND scope=? AND stage_pos=? AND eb_mode=? AND eb_value=? AND repeat=? AND status='ok'",
            (experiment_id, field_sha256, config_hash, build_id, scope, stage_pos, eb_mode, eb_value, repeat),
        ).fetchone()
        return row is not None

    def add_run(
        self,
        *,
        experiment_id: str,
        field_sha256: str,
        config_hash: str,
        build_id: str,
        eb_mode: str,
        eb_value: float,
        eb_abs: float,
        repeat: int,
        status: str,
        scope: str = "end_to_end",
        stage_pos: int = -1,
        error: str | None = None,
        compressed_bytes: int | None = None,
        compressed_sha256: str | None = None,
        output_sha256: str | None = None,
        started_at: str | None = None,
        timings: Mapping[str, Iterable[int]] | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> str:
        """Insert a run with its timings and metrics in one transaction.

        A previous non-ok row for the same combination is replaced, so a resumed
        experiment retries failures.
        """
        rid = str(uuid.uuid4())
        with self.transaction():
            old = self.conn.execute(
                "SELECT run_id FROM run WHERE experiment_id=? AND field_sha256=? AND config_hash=? "
                "AND build_id=? AND scope=? AND stage_pos=? AND eb_mode=? AND eb_value=? AND repeat=? "
                "AND status != 'ok'",
                (experiment_id, field_sha256, config_hash, build_id, scope, stage_pos, eb_mode, eb_value, repeat),
            ).fetchall()
            for (old_id,) in old:
                self.conn.execute("DELETE FROM timing WHERE run_id=?", (old_id,))
                self.conn.execute("DELETE FROM metric WHERE run_id=?", (old_id,))
                self.conn.execute("DELETE FROM run_cache WHERE run_id=?", (old_id,))
                self.conn.execute("DELETE FROM run WHERE run_id=?", (old_id,))
            self.conn.execute(
                "INSERT INTO run (run_id, experiment_id, field_sha256, config_hash, build_id, scope, "
                "stage_pos, eb_mode, eb_value, eb_abs, repeat, status, error, compressed_bytes, "
                "compressed_sha256, output_sha256, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rid, experiment_id, field_sha256, config_hash, build_id, scope, stage_pos,
                    eb_mode, float(eb_value), float(eb_abs), repeat, status, error, compressed_bytes,
                    compressed_sha256, output_sha256, started_at or utcnow(),
                ),
            )
            for phase, samples in (timings or {}).items():
                self.conn.executemany(
                    "INSERT INTO timing (run_id, phase, iteration, ns) VALUES (?, ?, ?, ?)",
                    [(rid, phase, i, int(ns)) for i, ns in enumerate(samples)],
                )
            for name, value in (metrics or {}).items():
                if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                    self.conn.execute(
                        "INSERT INTO metric (run_id, name, value) VALUES (?, ?, ?)", (rid, name, float(value))
                    )
                else:
                    self.conn.execute(
                        "INSERT INTO metric (run_id, name, value_json) VALUES (?, ?, ?)",
                        (rid, name, json.dumps(value, sort_keys=True, default=str)),
                    )
        return rid

    # ----------------------------------------------------------------- result cache
    def add_cache_key(self, key: Mapping[str, Any]) -> str:
        h = config_hash(key)
        self._insert_ignore("cache_key", {"key_hash": h, "kind": key["kind"], "canonical_json": canonical_json(key)})
        return h

    def add_code_fingerprint(self, fp: Mapping[str, Any]) -> str:
        h = config_hash(fp)
        self._insert_ignore("code_fingerprint", {"fingerprint": h, "scope": fp["scope"],
                                                 "files": json.dumps(fp["files"], sort_keys=True)})
        return h

    def record_run_cache(self, run_id: str, *, result_key: str, timing_key: str, code_fingerprint: str,
                         source_run_id: str | None = None, timings_reused: bool | None = None) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO run_cache (run_id, result_key, timing_key, code_fingerprint, source_run_id, "
            "timings_reused, reused_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, result_key, timing_key, code_fingerprint, source_run_id,
             None if timings_reused is None else int(timings_reused),
             utcnow() if source_run_id is not None else None),
        )

    def find_cached_run(self, result_key: str, timing_key: str, *, require_timing: bool,
                        exclude_experiment: str | None = None) -> tuple[str, bool] | None:
        """``(run_id, timing key matches)`` of an ok run that was *computed*
        (not itself reused) under ``result_key``; prefers a timing match, then
        the most recent."""
        row = self.conn.execute(
            "SELECT rc.run_id, rc.timing_key = ? AS tmatch FROM run_cache rc JOIN run r ON r.run_id = rc.run_id "
            "WHERE rc.result_key = ? AND rc.source_run_id IS NULL AND r.status = 'ok' "
            "AND r.experiment_id != ? " + ("AND rc.timing_key = ? " if require_timing else "")
            + "ORDER BY tmatch DESC, r.started_at DESC LIMIT 1",
            (timing_key, result_key, exclude_experiment or "", *((timing_key,) if require_timing else ())),
        ).fetchone()
        return (row[0], bool(row[1])) if row else None

    def reuse_run(self, source_run_id: str, *, experiment_id: str, copy_timings: bool,
                  result_key: str, timing_key: str, code_fingerprint: str) -> str:
        """Copy a computed run into ``experiment_id`` (same field, config, build,
        bound, repeat; all metrics; timings only if ``copy_timings``) and record
        where it came from."""
        rid = str(uuid.uuid4())
        cols = ("field_sha256, config_hash, build_id, scope, stage_pos, eb_mode, eb_value, eb_abs, repeat, "
                "status, error, compressed_bytes, compressed_sha256, output_sha256, started_at")
        with self.transaction():
            self.conn.execute(
                f"INSERT INTO run (run_id, experiment_id, {cols}) SELECT ?, ?, {cols} FROM run WHERE run_id = ?",
                (rid, experiment_id, source_run_id),
            )
            self.conn.execute("INSERT INTO metric (run_id, name, value, value_json) "
                              "SELECT ?, name, value, value_json FROM metric WHERE run_id = ?", (rid, source_run_id))
            if copy_timings:
                self.conn.execute("INSERT INTO timing (run_id, phase, iteration, ns) "
                                  "SELECT ?, phase, iteration, ns FROM timing WHERE run_id = ?", (rid, source_run_id))
            self.record_run_cache(rid, result_key=result_key, timing_key=timing_key,
                                  code_fingerprint=code_fingerprint, source_run_id=source_run_id,
                                  timings_reused=copy_timings)
        return rid

    # ----------------------------------------------------------------- shards
    def merge(self, other: str | Path) -> None:
        """Copy every row of another store into this one (idempotent)."""
        self.conn.execute("ATTACH DATABASE ? AS shard", (str(other),))
        try:
            row = self.conn.execute("SELECT value FROM shard.schema_meta WHERE key='schema_version'").fetchone()
            if row is None or row[0] != SCHEMA_VERSION:
                raise RuntimeError(f"{other}: schema version mismatch")
            with self.transaction():
                present = {r[0] for r in self.conn.execute("SELECT name FROM shard.sqlite_master WHERE type='table'")}
                for t in TABLES:
                    if t in present:  # shards written before the cache tables existed lack them
                        self.conn.execute(f"INSERT OR IGNORE INTO main.{t} SELECT * FROM shard.{t}")
        finally:
            self.conn.execute("DETACH DATABASE shard")

    # ----------------------------------------------------------------- queries
    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchall()

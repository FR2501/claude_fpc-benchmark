-- fpcbench provenance store, schema version 1.
-- Every key is a content hash, so recording the same thing twice yields one row
-- and shard databases merge safely with INSERT OR IGNORE.

CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS source_file (
  sha256        TEXT PRIMARY KEY,
  size_bytes    INTEGER NOT NULL,
  path          TEXT NOT NULL,        -- path at registration; informational
  dataset       TEXT,                 -- e.g. 'nyx'
  origin_url    TEXT,
  registered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS field (
  sha256        TEXT PRIMARY KEY,     -- hash of canonical array bytes (C order, little-endian)
  source_sha256 TEXT REFERENCES source_file(sha256),  -- NULL for synthetic fields
  locator       TEXT NOT NULL,        -- e.g. HDF5 dataset path, 'raw', 'synthetic:<generator>'
  name          TEXT NOT NULL,        -- e.g. 'temperature'
  dtype         TEXT NOT NULL,        -- 'float32' | 'float64'
  shape         TEXT NOT NULL,        -- JSON array
  value_min     REAL,
  value_max     REAL                  -- used for rel -> abs conversion
);

CREATE TABLE IF NOT EXISTS code_version (
  code_id      TEXT PRIMARY KEY,      -- sha256(commit || diff || untracked)
  package      TEXT NOT NULL,
  version      TEXT,                  -- package __version__
  git_commit   TEXT NOT NULL,
  git_branch   TEXT,
  is_dirty     INTEGER NOT NULL,
  diff         TEXT,                  -- full patch when dirty
  untracked    TEXT                   -- JSON list of untracked files
);

CREATE TABLE IF NOT EXISTS build (
  build_id        TEXT PRIMARY KEY,   -- sha256 of the fields below
  backend         TEXT NOT NULL,      -- 'libpressio' | 'python:reference' | 'python:numba' | 'python:cpp'
  compressor_id   TEXT NOT NULL,      -- 'sz3', 'zfp', 'pqe'
  version         TEXT,               -- pressio:version, or fpcbench version
  version_tuple   TEXT,               -- JSON [epoch, major, minor, patch]
  libpressio_ver  TEXT,
  compile_config  TEXT,               -- JSON from get_compile_config()
  libraries       TEXT                -- JSON {name or path: version or sha256}
);

CREATE TABLE IF NOT EXISTS environment (
  env_id         TEXT PRIMARY KEY,    -- sha256 of canonical JSON of the columns below
  hostname       TEXT,
  os             TEXT,
  kernel         TEXT,
  cpu_model      TEXT,
  cpu_flags      TEXT,
  n_cores        INTEGER,
  mem_bytes      INTEGER,
  gpu            TEXT,
  python_version TEXT,
  numpy_version  TEXT,
  pip_freeze     TEXT,
  spack_lock_sha256 TEXT,
  details        TEXT                 -- JSON, anything else
);

CREATE TABLE IF NOT EXISTS config (
  config_hash    TEXT PRIMARY KEY,
  component      TEXT NOT NULL,       -- 'pqe_pipeline', 'pressio', 'lorenzo', ...
  schema_version INTEGER NOT NULL,
  canonical_json TEXT NOT NULL        -- the exact text that was hashed
);

CREATE TABLE IF NOT EXISTS pipeline_stage (   -- which stage configs a pipeline uses
  pipeline_hash TEXT NOT NULL REFERENCES config(config_hash),
  position      INTEGER NOT NULL,
  slot          TEXT NOT NULL,        -- 'predictor', 'quantizer', ...
  stage_hash    TEXT NOT NULL REFERENCES config(config_hash),
  PRIMARY KEY (pipeline_hash, position)
);

CREATE TABLE IF NOT EXISTS experiment (
  experiment_id TEXT PRIMARY KEY,     -- uuid
  name          TEXT NOT NULL,
  spec_yaml     TEXT NOT NULL,        -- as written
  spec_hash     TEXT NOT NULL,        -- of the resolved spec
  code_id       TEXT NOT NULL REFERENCES code_version(code_id),
  env_id        TEXT NOT NULL REFERENCES environment(env_id),
  command_line  TEXT,
  started_at    TEXT NOT NULL,
  finished_at   TEXT
);

CREATE TABLE IF NOT EXISTS run (
  run_id        TEXT PRIMARY KEY,     -- uuid
  experiment_id TEXT NOT NULL REFERENCES experiment(experiment_id),
  field_sha256  TEXT NOT NULL REFERENCES field(sha256),
  config_hash   TEXT NOT NULL REFERENCES config(config_hash),
  build_id      TEXT NOT NULL REFERENCES build(build_id),
  scope         TEXT NOT NULL,        -- 'end_to_end' | 'stage' | 'diagnostic_open_loop'
  stage_pos     INTEGER NOT NULL DEFAULT -1,  -- -1 unless scope = 'stage' (NULLs would defeat UNIQUE)
  eb_mode       TEXT NOT NULL,        -- as requested
  eb_value      REAL NOT NULL,
  eb_abs        REAL NOT NULL,        -- what was passed to the compressor
  repeat        INTEGER NOT NULL,
  status        TEXT NOT NULL,        -- 'ok' | 'error' | 'bound_violated'
  error         TEXT,
  compressed_bytes  INTEGER,
  compressed_sha256 TEXT,             -- detects nondeterminism across repeats
  output_sha256     TEXT,
  started_at    TEXT NOT NULL,
  UNIQUE (experiment_id, field_sha256, config_hash, build_id,
          scope, stage_pos, eb_mode, eb_value, repeat)
);

CREATE TABLE IF NOT EXISTS timing (   -- raw samples, not summaries
  run_id    TEXT NOT NULL REFERENCES run(run_id),
  phase     TEXT NOT NULL,            -- 'compress' | 'decompress' | 'forward' | 'inverse'
  iteration INTEGER NOT NULL,         -- 0 = warm-up
  ns        INTEGER NOT NULL,
  PRIMARY KEY (run_id, phase, iteration)
);

CREATE TABLE IF NOT EXISTS metric (
  run_id     TEXT NOT NULL REFERENCES run(run_id),
  name       TEXT NOT NULL,           -- 'error:psnr', 'size:compression_ratio', 'stage:code_entropy_bits'
  value      REAL,
  value_json TEXT,                    -- for non-scalar results
  PRIMARY KEY (run_id, name)
);

CREATE INDEX IF NOT EXISTS run_by_config ON run(config_hash);
CREATE INDEX IF NOT EXISTS run_by_field ON run(field_sha256);

-- Run-level result cache (see fpcbench.provenance.cache). Added in place to
-- schema version 1: the tables are new, so older stores just gain them.
CREATE TABLE IF NOT EXISTS cache_key (  -- exactly what was compared on a cache lookup
  key_hash       TEXT PRIMARY KEY,
  kind           TEXT NOT NULL,         -- 'result' | 'timing'
  canonical_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS code_fingerprint (  -- source files a run depends on
  fingerprint TEXT PRIMARY KEY,         -- sha256 of canonical JSON of {scope, files}
  scope       TEXT NOT NULL,            -- 'pqe' | 'pressio' | 'package'
  files       TEXT NOT NULL             -- JSON {relative path: sha256}
);

CREATE TABLE IF NOT EXISTS run_cache (
  run_id           TEXT PRIMARY KEY REFERENCES run(run_id),
  result_key       TEXT NOT NULL REFERENCES cache_key(key_hash),
  timing_key       TEXT NOT NULL REFERENCES cache_key(key_hash),
  code_fingerprint TEXT NOT NULL REFERENCES code_fingerprint(fingerprint),
  source_run_id    TEXT REFERENCES run(run_id),  -- NULL: computed here; else the run that computed it
  timings_reused   INTEGER,             -- reused runs: 1 = timings copied, 0 = no timings
  reused_at        TEXT
);

CREATE INDEX IF NOT EXISTS run_cache_by_key ON run_cache(result_key);

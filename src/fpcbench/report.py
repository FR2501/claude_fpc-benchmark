"""Reports from a provenance store: a flat CSV, a Markdown summary, and plots.

``fpcbench report results.sqlite --experiment e1-rd-baseline --out results/e1``

- ``runs.csv``: one row per run (field, compressor, bound, status, size,
  every scalar metric, median timings excluding the warm-up iteration).
- ``summary.md``: per-experiment tables (rate-distortion, PQE vs. baseline,
  or fixed-PSNR strategy comparison, depending on what the experiment ran).
- PNG plots when matplotlib is installed (``pip install -e '.[plot]'``).

Every row carries ``experiment_id``, ``config_hash``, ``build_id`` and
``field_sha256`` so a plotted point can be traced back to its provenance.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml

from fpcbench.metrics import PASSTHROUGH_MAX_CR, passthrough_suspect
from fpcbench.provenance import ProvenanceStore

#: Categorical slots in fixed order (validated palette, light surface).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def latest_experiment(store: ProvenanceStore, name_or_id: str) -> dict[str, Any]:
    rows = store.query(
        "SELECT * FROM experiment WHERE experiment_id=? OR name=? ORDER BY started_at DESC LIMIT 1",
        (name_or_id, name_or_id),
    )
    if not rows:
        raise KeyError(f"no experiment named or with id {name_or_id!r}")
    return dict(rows[0])


def load_runs(store: ProvenanceStore, experiment_id: str) -> list[dict[str, Any]]:
    runs = [
        dict(r)
        for r in store.query(
            "SELECT r.*, f.name AS field, f.locator, f.shape, f.dtype, s.dataset, c.component, c.canonical_json, "
            "rc.source_run_id AS cache_source, rc.timings_reused AS cache_timings_reused "
            "FROM run r JOIN field f ON f.sha256 = r.field_sha256 "
            "LEFT JOIN run_cache rc ON rc.run_id = r.run_id "
            "LEFT JOIN source_file s ON s.sha256 = f.source_sha256 "
            "JOIN config c ON c.config_hash = r.config_hash WHERE r.experiment_id=? "
            "ORDER BY f.name, r.config_hash, r.eb_mode, r.eb_value, r.repeat",
            (experiment_id,),
        )
    ]
    by_id = {r["run_id"]: r for r in runs}
    for m in store.query(
        "SELECT m.run_id, m.name, m.value, m.value_json FROM metric m JOIN run r ON r.run_id = m.run_id "
        "WHERE r.experiment_id=?",
        (experiment_id,),
    ):
        r = by_id[m["run_id"]]
        r[m["name"]] = m["value"] if m["value"] is not None else json.loads(m["value_json"])
    samples: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for t in store.query(
        "SELECT t.run_id, t.phase, t.iteration, t.ns FROM timing t JOIN run r ON r.run_id = t.run_id "
        "WHERE r.experiment_id=?",
        (experiment_id,),
    ):
        samples[(t["run_id"], t["phase"])].append((t["iteration"], t["ns"]))
    for (rid, phase), s in samples.items():
        s.sort()
        timed = [ns for it, ns in s if it > 0] or [ns for _, ns in s]
        by_id[rid][f"time:{phase}_median_s"] = statistics.median(timed) / 1e9
    for r in runs:
        r["suspect"] = (
            "passthrough"
            if r["status"] == "ok" and passthrough_suspect(r.get("size:compression_ratio"), r.get("error:max_abs"),
                                                           r.get("eb_abs"))
            else None
        )
        r.setdefault("info:compressor", _label(r))
        r["compressor"] = r["info:compressor"]
        if r.get("time:compress_median_s"):
            mb = _field_nbytes(r) / 2**20
            r["throughput:compress_MiBps"] = mb / r["time:compress_median_s"]
            if r.get("time:decompress_median_s"):
                r["throughput:decompress_MiBps"] = mb / r["time:decompress_median_s"]
    return runs


def _field_nbytes(r: dict[str, Any]) -> int:
    n = math.prod(json.loads(r["shape"]))
    return n * (8 if r["dtype"] == "float64" else 4)


def _label(r: dict[str, Any]) -> str:
    cfg = json.loads(r["canonical_json"])
    if cfg.get("component") == "pressio":
        return f"pressio:{cfg['compressor_id']}"
    return "pqe:" + "-".join(cfg[s]["type"] for s in ("predictor", "quantizer", "coder", "lossless") if s in cfg)


CSV_FIRST = [
    "experiment_id", "field", "dataset", "compressor", "eb_mode", "eb_value", "eb_abs", "repeat", "status",
    "compressed_bytes", "size:compression_ratio", "size:bit_rate", "error:psnr", "error:max_abs", "error:rmse",
    "error:bound_violations", "suspect", "time:compress_median_s", "time:decompress_median_s",
]
CSV_SKIP = {"canonical_json", "error", "search:trace", "shape", "_spec_order"}


def write_csv(runs: list[dict[str, Any]], path: Path) -> None:
    keys: list[str] = list(CSV_FIRST)
    for r in runs:
        for k, v in r.items():
            if k not in keys and k not in CSV_SKIP and not isinstance(v, (list, dict)):
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            w.writerow({k: r.get(k) for k in keys})


# --------------------------------------------------------------------- summaries


def _ok(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rate-distortion points: first repeat, finished, and not a suspected raw copy."""
    return [r for r in runs if r["repeat"] == 0 and r["status"] in ("ok", "bound_violated", "target_missed")
            and not r.get("suspect")]


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        if math.isinf(v):
            return "inf"
        return f"{v:.{nd}g}" if abs(v) < 1e4 else f"{v:,.0f}"
    return str(v)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    def cell(v: Any) -> str:  # a literal "|" (e.g. "zero | fixed+bsc") would split the cell
        return _fmt(v).replace("|", "\\|")

    out = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def compressor_order(runs: list[dict[str, Any]]) -> list[str]:
    """Compressor names in experiment-spec order (``_spec_order`` on the runs), else first seen."""
    present = {r["compressor"] for r in runs}
    seen: list[str] = [n for n in (runs[0].get("_spec_order", []) if runs else []) if n in present]
    for r in runs:
        if r["compressor"] not in seen:
            seen.append(r["compressor"])
    return seen


def summarize(exp: dict[str, Any], runs: list[dict[str, Any]], hints: dict[str, Any]) -> str:
    lines = [f"# {exp['name']}", "", f"- experiment id: `{exp['experiment_id']}`",
             f"- started {exp['started_at']}, finished {exp['finished_at'] or 'not finished'}",
             f"- code: `{exp['code_id'][:12]}`, environment: `{exp['env_id'][:12]}`", ""]
    status = defaultdict(int)
    for r in runs:
        status[r["status"]] += 1
    lines.append("Runs by status: " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())) + "")
    modes = defaultdict(int)
    for r in runs:
        if "exec:workers" in r:
            modes[(int(r["exec:workers"]), int(r.get("exec:threads_per_worker") or 0),
                   int(r.get("exec:cpu", -1)) >= 0)] += 1
    if modes:
        desc = [f"{n} runs " + ("serial" if w == 1 else f"with {w} concurrent workers")
                + (f", {t} thread(s) each" if t else "") + (", pinned" if p else "")
                for (w, t, p), n in sorted(modes.items())]
        lines.append("")
        lines.append("Execution: " + "; ".join(desc) + "."
                     + (" Timings of parallel runs share memory bandwidth and caches with other runs; "
                        "rerun with `--jobs 1` for timing comparisons." if any(w > 1 for w, _, _ in modes) else ""))
    reused = [r for r in runs if r.get("cache_source")]
    if reused:
        no_t = sum(1 for r in reused if not r.get("cache_timings_reused"))
        lines += ["", f"Cache: {len(reused)} of {len(runs)} runs reused from earlier experiments with identical "
                  "inputs, configs, builds and relevant code (`run_cache` table points to the computing run)"
                  + (f"; {no_t} of them without timings (computed on another machine or with other "
                     "execution settings)." if no_t else ".")]
    peaks = [r for r in runs if r.get("mem:peak_rss_bytes")]
    if peaks:
        top = max(peaks, key=lambda r: r["mem:peak_rss_bytes"])
        lines.append("")
        lines.append(f"Largest measured run: {top['mem:peak_rss_bytes'] / 2**30:.2f} GiB peak memory "
                     f"({top['compressor']} on {top['field']}, {top['eb_mode']}={top['eb_value']:g}).")
    errors = [r for r in runs if r["status"] == "error"]
    if errors:
        lines += ["", "## Errors (first line of each distinct message)", ""]
        seen = set()
        for r in errors:
            msg = (r.get("error") or "").strip().splitlines()[-1:] or [""]
            k = (r["compressor"], msg[0])
            if k not in seen:
                seen.add(k)
                lines.append(f"- {r['compressor']}: `{msg[0][:200]}`")
    suspects = [r for r in runs if r["repeat"] == 0 and r.get("suspect")]
    if suspects:
        lines += ["", "## Suspicious runs (left out of tables and plots)", "",
                  f"Reconstruction is bit-exact under a non-zero bound and CR <= {PASSTHROUGH_MAX_CR}: the "
                  "compressor most likely stored the input uncompressed (MGARD-X does this when its output "
                  "would be larger than the input).", ""]
        lines.append(_table(["field", "compressor", "bound", "CR", "max err"],
                            [[r["field"], r["compressor"], f"{r['eb_mode']}={r['eb_value']:g}",
                              r["size:compression_ratio"], r["error:max_abs"]] for r in suspects]))
    ok = _ok(runs)
    bound_runs = [r for r in ok if "/" not in r["eb_mode"]]
    target_runs = [r for r in ok if "/" in r["eb_mode"]]
    sep = hints.get("series_sep")
    if hints.get("scan_order"):
        from fpcbench.scanreport import scan_tables

        lines += ["", *scan_tables(bound_runs)]
        bound_runs = []
    if bound_runs and not sep:
        lines += ["", *rd_pivot(bound_runs)]
        lines += ["", "## Rate-distortion", ""]
        rows = [
            [r["field"], r["compressor"], f"{r['eb_mode']}={r['eb_value']:g}", r["size:compression_ratio"],
             r["size:bit_rate"], r["error:psnr"], r["error:max_abs"] / r["eb_abs"] if r["eb_abs"] > 0 else None,
             r["error:bound_violations"], r.get("throughput:compress_MiBps"), r.get("throughput:decompress_MiBps")]
            for r in bound_runs
        ]
        lines.append(_table(["field", "compressor", "bound", "CR", "bits/value", "PSNR dB", "max err / bound",
                             "violations", "comp MiB/s", "decomp MiB/s"], rows))
    if sep and bound_runs:
        lines += ["", *prediction_tables(bound_runs, sep)]
    base, cand = hints.get("baseline"), hints.get("candidate")
    if base and cand and bound_runs:
        lines += ["", f"## {cand} vs. {base}", "",
                  "Size ratio > 1 means the candidate is larger. Same field, same requested bound.", ""]
        lines.append(_table(["field", "bound", "size ratio", "PSNR diff dB", "cand. max err / bound",
                             "base max err / bound"], [list(p) for p in pairs(bound_runs, base, cand)]))
    if target_runs:
        lines += ["", "## Fixed-PSNR targets", "",
                  "`convert` passes SZ3's closed-form PSNR->abs bound; `search` bisects to the loosest bound "
                  "meeting the target on this field. Overshoot = achieved - target PSNR. Saving = bits "
                  "saved by search relative to convert.", ""]
        rows = []
        idx = {(r["field"], r["compressor"], r["eb_mode"], r["eb_value"]): r for r in target_runs}
        for (f, c, mode, t), r in sorted(idx.items()):
            if not mode.endswith("/convert"):
                continue
            s = idx.get((f, c, mode.replace("/convert", "/search"), t))
            saving = 1 - s["size:bit_rate"] / r["size:bit_rate"] if s else None
            rows.append([f, c, t, r["size:bit_rate"], r["target:achieved_minus_target"],
                         s["size:bit_rate"] if s else None, s["target:achieved_minus_target"] if s else None,
                         s["eb_abs"] / r["eb_abs"] if s else None, saving])
        lines.append(_table(["field", "compressor", "target dB", "convert bits/value", "convert overshoot dB",
                             "search bits/value", "search overshoot dB", "search bound / convert bound",
                             "saving"], rows))
    return "\n".join(lines) + "\n"


def rd_pivot(runs: list[dict[str, Any]]) -> list[str]:
    """Bits per value of every compressor side by side, one row per field and requested bound.

    The smallest rate in a row is bold. Runs that violated their bound are marked ``!`` and
    are not eligible as best.
    """
    order = compressor_order(runs)
    idx = {(r["field"], r["eb_mode"], r["eb_value"], r["compressor"]): r for r in runs}
    keys = sorted({(r["field"], r["eb_mode"], r["eb_value"]) for r in runs}, key=lambda k: (k[0], k[1], -k[2]))
    wins: dict[str, int] = defaultdict(int)
    rows = []
    for f, mode, v in keys:
        cells = {c: idx.get((f, mode, v, c)) for c in order}
        valid = {c: r["size:bit_rate"] for c, r in cells.items()
                 if r is not None and r["status"] == "ok" and r["size:bit_rate"] is not None}
        best = min(valid, key=valid.get) if valid else None
        if best:
            wins[best] += 1
        row: list[Any] = [f, f"{mode}={v:g}"]
        for c in order:
            r = cells[c]
            if r is None:
                row.append(None)
                continue
            txt = _fmt(r["size:bit_rate"])
            if r["status"] != "ok":
                txt += " !"
            row.append(f"**{txt}**" if c == best else txt)
        row.append(best or "-")
        rows.append(row)
    out = ["## Bits per value by compressor", "",
           "Lowest rate per row in bold; `!` = bound violated (not eligible). "
           "Best in " + ", ".join(f"{c} {wins[c]}" for c in order if wins[c]) + f" of {len(rows)} rows.", ""]
    out.append(_table(["field", "bound", *order, "best"], rows))
    return out


def _split(runs: list[dict[str, Any]], sep: str) -> tuple[list[str], list[str]]:
    series: list[str] = []
    panels: list[str] = []
    for name in compressor_order(runs):
        a, _, b = name.partition(sep)
        if a not in series:
            series.append(a)
        if b not in panels:
            panels.append(b)
    return series, panels


def prediction_tables(runs: list[dict[str, Any]], sep: str) -> list[str]:
    """Bits/value per series (e.g. predictor) for each panel (e.g. backend),
    plus the order-0 code entropy, with the winner per row."""
    series, panels = _split(runs, sep)
    idx = {(r["field"], r["compressor"], r["eb_mode"], r["eb_value"]): r for r in runs}
    keys = sorted({(r["field"], r["eb_mode"], r["eb_value"]) for r in runs}, key=lambda k: (k[0], k[1], -k[2]))
    out = ["## Bits per value by predictor and backend", "",
           "Each cell: bits per value (lower is better); the best predictor per backend is in bold. "
           "`H0` is the order-0 entropy of the quantization codes (outliers and tables excluded), "
           "the coder-independent rate of each predictor.", ""]
    header = ["field", "bound"]
    for pnl in panels:
        header += [f"{sv} {pnl}" for sv in series]
    header += [f"{sv} H0" for sv in series] + ["best arm"]
    rows = []
    best_arm: dict[str, int] = defaultdict(int)
    wins: dict[str, dict[str, int]] = {p: defaultdict(int) for p in panels}
    for f, mode, v in keys:
        row: list[Any] = [f, f"{mode}={v:g}"]
        for pnl in panels:
            vals = [idx.get((f, f"{sv}{sep}{pnl}", mode, v)) for sv in series]
            br = [r["size:bit_rate"] if r else None for r in vals]
            finite = [b for b in br if b is not None]
            best = min(finite) if finite else None
            for sv, b in zip(series, br):
                if b is not None and b == best:
                    wins[pnl][sv] += 1
                row.append(f"**{b:.3g}**" if b is not None and b == best else (f"{b:.3g}" if b is not None else "-"))
        for sv in series:
            r = next((idx.get((f, f"{sv}{sep}{pnl}", mode, v)) for pnl in panels
                      if idx.get((f, f"{sv}{sep}{pnl}", mode, v), {}).get("stage:code_entropy_bits") is not None), None)
            row.append(f"{r['stage:code_entropy_bits']:.3g}" if r else "-")
        cands = [r for (ff, _, mm, vv), r in idx.items() if ff == f and mm == mode and vv == v]
        b = min(cands, key=lambda r: r["size:bit_rate"])
        best_arm[b["compressor"]] += 1
        row.append(b["compressor"].replace(sep, " "))
        rows.append(row)
    out.append(_table(header, rows))
    out += ["", "Wins (rows where the predictor is best, per backend): " + "; ".join(
        f"{pnl}: " + ", ".join(f"{sv} {wins[pnl][sv]}" for sv in series) for pnl in panels)]
    out += ["", "Best arm overall: " + ", ".join(
        f"{k.replace(sep, ' ')} {v}" for k, v in sorted(best_arm.items(), key=lambda kv: -kv[1]))]
    return out


def pairs(runs: list[dict[str, Any]], base: str, cand: str):
    idx = {(r["field"], r["compressor"], r["eb_mode"], r["eb_value"]): r for r in runs}
    for (f, c, mode, v), b in sorted(idx.items()):
        if c != base:
            continue
        k = idx.get((f, cand, mode, v))
        if k is None:
            continue
        yield (f, f"{mode}={v:g}", k["compressed_bytes"] / b["compressed_bytes"],
               k["error:psnr"] - b["error:psnr"], k["error:max_abs"] / k["eb_abs"],
               b["error:max_abs"] / b["eb_abs"])


# --------------------------------------------------------------------- plots


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)


def _plain_log(axis) -> None:
    """Log scale with plain tick labels (2, 3, 4) instead of 2x10^0 for rates."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_minor_locator(LogLocator(base=10, subs=tuple(range(1, 10))))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


#: fields per figure; more fields go to numbered pages (``rate_vs_bound_2.png`` ...)
FIELDS_PER_PAGE = 12
PREDICTION_FIELDS_PER_PAGE = 8


def _pages(fields: list[str], n: int) -> list[tuple[str, list[str]]]:
    """``[("", fields)]`` if they fit on one page, else ``[("_1", ...), ("_2", ...), ...]``."""
    if len(fields) <= n:
        return [("", fields)]
    return [(f"_{i // n + 1}", fields[i:i + n]) for i in range(0, len(fields), n)]


def plot(runs: list[dict[str, Any]], out: Path, hints: dict[str, Any]) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    if hints.get("scan_order"):
        from fpcbench.scanreport import scan_plot

        bound_runs = [r for r in _ok(runs) if "/" not in r["eb_mode"]]
        path = scan_plot(plt, bound_runs, out) if bound_runs else None
        return [path] if path else []
    order = compressor_order(runs)
    if len(order) > len(SERIES_COLORS) and not hints.get("series_sep"):
        raise ValueError(f"{len(order)} compressors; split the plot (at most {len(SERIES_COLORS)} series)")
    color = {c: SERIES_COLORS[i % len(SERIES_COLORS)] for i, c in enumerate(order)}
    written = []
    ok = _ok(runs)
    bound_runs = [r for r in ok if "/" not in r["eb_mode"]]
    fields = sorted({r["field"] for r in ok})

    sep = hints.get("series_sep")
    if sep and bound_runs:
        for suffix, page in _pages(fields, PREDICTION_FIELDS_PER_PAGE):
            written.append(_prediction_grid(plt, bound_runs, page, sep, out, f"prediction_grid{suffix}.png"))
    for suffix, page in (_pages(fields, FIELDS_PER_PAGE) if bound_runs and not sep else []):
        n = len(page)
        cols = min(3, n)
        nrows = math.ceil(n / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(4.6 * cols, 3.6 * nrows), squeeze=False)
        for ax, f in zip(axes.flat, page):
            for c in order:
                pts = sorted((r["size:bit_rate"], r["error:psnr"]) for r in bound_runs
                             if r["field"] == f and r["compressor"] == c and math.isfinite(r["error:psnr"]))
                if pts:
                    ax.plot(*zip(*pts), color=color[c], linewidth=2, marker="o", markersize=4, label=c)
            _style(ax, "bits per value", "PSNR (dB)", f)
            ax.set_xscale("log")
            _plain_log(ax.xaxis)
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False)
        fig.suptitle("Rate-distortion (higher and further left is better)", color=TEXT, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.06 + 0.02 * (len(labels) > 4), 1, 0.96))
        p = out / f"rate_distortion{suffix}.png"
        fig.savefig(p, dpi=150, facecolor="white")
        plt.close(fig)
        written.append(p)

    base, cand = hints.get("baseline"), hints.get("candidate")
    if base and cand and bound_runs:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
        for i, f in enumerate(fields):
            pts = []
            for r in bound_runs:
                if r["field"] == f and r["compressor"] == base:
                    k = next((k for k in bound_runs if k["field"] == f and k["compressor"] == cand
                              and k["eb_mode"] == r["eb_mode"] and k["eb_value"] == r["eb_value"]), None)
                    if k:
                        pts.append((r["eb_value"], k["compressed_bytes"] / r["compressed_bytes"],
                                    k["error:psnr"] - r["error:psnr"]))
            if not pts:
                continue
            pts.sort()
            col = SERIES_COLORS[i % len(SERIES_COLORS)]
            a1.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=2, marker="o", markersize=4, label=f)
            a2.plot([p[0] for p in pts], [p[2] for p in pts], color=col, linewidth=2, marker="o", markersize=4, label=f)
        a1.axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
        a2.axhline(0.0, color=TEXT2, linewidth=1, linestyle="--")
        for a, yl, t in ((a1, "size ratio (candidate / baseline)", "Compressed size"),
                         (a2, "PSNR difference (dB)", "Quality")):
            _style(a, "requested bound", yl, t)
            a.set_xscale("log")
        a1.legend(frameon=False, fontsize=8)
        fig.suptitle(f"{cand} vs. {base}", color=TEXT, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        p = out / "candidate_vs_baseline.png"
        fig.savefig(p, dpi=150, facecolor="white")
        plt.close(fig)
        written.append(p)

    if bound_runs and not sep:
        for suffix, page in _pages(fields, FIELDS_PER_PAGE):
            written += _bound_plots(plt, runs, page, order, color, hints.get("reference"), out, suffix)

    target_runs = [r for r in ok if "/" in r["eb_mode"]]
    if target_runs:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4))
        for c in order:
            for strat, ls in (("convert", "--"), ("search", "-")):
                rs = [r for r in target_runs if r["compressor"] == c and r["eb_mode"].endswith("/" + strat)]
                if not rs:
                    continue
                by_t = defaultdict(list)
                for r in rs:
                    by_t[r["eb_value"]].append(r)
                ts = sorted(by_t)
                # geometric mean over fields of bits/value; mean overshoot
                br = [math.exp(statistics.fmean(math.log(r["size:bit_rate"]) for r in by_t[t])) for t in ts]
                ov = [statistics.fmean(r["target:achieved_minus_target"] for r in by_t[t]) for t in ts]
                kw = dict(color=color[c], linestyle=ls, linewidth=2, marker="o", markersize=4, label=f"{c} ({strat})")
                a1.plot(ts, br, **kw)
                a2.plot(ts, ov, **kw)
        _style(a1, "target PSNR (dB)", "bits per value (geo. mean over fields)", "Rate at a fixed PSNR")
        a1.set_yscale("log")
        _plain_log(a1.yaxis)
        _style(a2, "target PSNR (dB)", "achieved - target (dB)", "Overshoot")
        a2.axhline(0.0, color=TEXT2, linewidth=1)
        handles, labels = a1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=8)
        fig.suptitle("Fixed-PSNR: SZ3-style conversion (dashed) vs. bound search (solid)", color=TEXT, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.08 + 0.04 * (len(labels) > 4), 1, 0.93))
        p = out / "fixed_psnr.png"
        fig.savefig(p, dpi=150, facecolor="white")
        plt.close(fig)
        written.append(p)
    return written


def _bound_marks(r: dict[str, Any]) -> str | None:
    """Why a finished bound run is not a valid point: ``violated``, ``passthrough`` or None."""
    if r["status"] == "bound_violated":
        return "violated"
    if r.get("suspect"):
        return "passthrough"
    return None


_MARK_STYLE = {
    "violated": dict(marker="x", markersize=7, linestyle="none", markeredgewidth=1.8),
    "passthrough": dict(marker="s", markersize=6, linestyle="none", markerfacecolor="white", markeredgewidth=1.5),
}
_MARK_LABEL = {"violated": "bound violated (not a valid point)", "passthrough": "stored raw (not a valid point)"}


def _bound_plots(plt, runs, fields, order, color, reference: str | None, out: Path,
                 suffix: str = "") -> list[Path]:
    """Rate against the requested bound, and size relative to a reference compressor.

    PSNR-vs-rate hides whether a compressor uses its max-error budget; at a fixed pointwise
    bound the fair comparison is bits per value at that bound. Lines join valid runs only;
    bound-violating and raw-copy runs are drawn as separate marks.
    """
    from matplotlib.lines import Line2D

    sweep = [r for r in runs if r["repeat"] == 0 and "/" not in r["eb_mode"]
             and r["status"] in ("ok", "bound_violated")]
    modes = sorted({r["eb_mode"] for r in sweep})
    xlabel = f"requested bound ({modes[0]})" if len(modes) == 1 else "requested bound"
    idx = {(r["field"], r["compressor"], r["eb_mode"], r["eb_value"]): r for r in sweep}
    n = len(fields)
    cols = min(3, n)
    nrows = math.ceil(n / cols)
    written = []

    def finish(fig, axes, handles, title, name):
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        axes[0][0].invert_xaxis()   # loose -> tight, left to right (axes are shared)
        ncol = min(len(handles), 2 if cols == 1 else 4)
        fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, fontsize=9)
        fig.suptitle(title, color=TEXT, x=0.01, ha="left")
        rows_leg = math.ceil(len(handles) / ncol)
        fig.tight_layout(rect=(0, 0.035 * rows_leg + 0.01, 1, 0.96))
        p = out / name
        fig.savefig(p, dpi=150, facecolor="white")
        plt.close(fig)
        written.append(p)

    def mark_handles(seen):
        return [Line2D([], [], color=TEXT2, label=_MARK_LABEL[m], **_MARK_STYLE[m]) for m in _MARK_STYLE if m in seen]

    # 1) bits per value against the requested bound
    fig, axes = plt.subplots(nrows, cols, figsize=(4.6 * cols, 3.6 * nrows), squeeze=False, sharex=True)
    seen: set[str] = set()
    for ax, f in zip(axes.flat, fields):
        for c in order:
            rs = sorted((r for r in sweep if r["field"] == f and r["compressor"] == c), key=lambda r: r["eb_value"])
            good = [(r["eb_value"], r["size:bit_rate"]) for r in rs if not _bound_marks(r)]
            if good:
                ax.plot(*zip(*good), color=color[c], linewidth=2, marker="o", markersize=4)
            for m in _MARK_STYLE:
                pts = [(r["eb_value"], r["size:bit_rate"]) for r in rs if _bound_marks(r) == m]
                if pts:
                    seen.add(m)
                    ax.plot(*zip(*pts), color=color[c], **_MARK_STYLE[m])
        _style(ax, xlabel, "bits per value", f)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log(ax.yaxis)
    present = [c for c in order if any(r["compressor"] == c for r in sweep)]
    handles = [Line2D([], [], color=color[c], linewidth=2, marker="o", markersize=4, label=c) for c in present]
    finish(fig, axes, handles + mark_handles(seen), "Rate at each requested max-error bound (lower is better)",
           f"rate_vs_bound{suffix}.png")

    # 2) compressed size relative to the reference compressor at the same bound
    if reference and any(r["compressor"] == reference for r in sweep):
        fig, axes = plt.subplots(nrows, cols, figsize=(4.6 * cols, 3.6 * nrows), squeeze=False, sharex=True)
        seen = set()
        for ax, f in zip(axes.flat, fields):
            for c in order:
                if c == reference:
                    continue
                good, marked = [], defaultdict(list)
                for (ff, cc, mode, v), r in sorted(idx.items(), key=lambda kv: kv[0][3]):
                    if ff != f or cc != c:
                        continue
                    b = idx.get((f, reference, mode, v))
                    if b is None or _bound_marks(b):
                        continue   # no valid reference point to compare against
                    pt = (v, r["compressed_bytes"] / b["compressed_bytes"])
                    m = _bound_marks(r)
                    (marked[m] if m else good).append(pt)
                if good:
                    ax.plot(*zip(*good), color=color[c], linewidth=2, marker="o", markersize=4)
                for m, pts in marked.items():
                    seen.add(m)
                    ax.plot(*zip(*pts), color=color[c], **_MARK_STYLE[m])
            ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
            _style(ax, xlabel, f"size / {reference}", f)
            ax.set_xscale("log")
            ax.set_yscale("log")
            _plain_log(ax.yaxis)
        handles = [Line2D([], [], color=color[c], linewidth=2, marker="o", markersize=4, label=c)
                   for c in present if c != reference]
        finish(fig, axes, handles + mark_handles(seen),
               f"Compressed size relative to {reference} at the same bound (below 1 = smaller than {reference})",
               f"size_vs_reference{suffix}.png")
    return written


def _prediction_grid(plt, runs, fields, sep, out: Path, name: str = "prediction_grid.png") -> Path:
    """Rows: fields. Columns: one per backend, then the order-0 code entropy.
    Lines: one per predictor. x: requested bound, loose (left) to tight (right)."""
    series, panels = _split(runs, sep)
    color = {sv: SERIES_COLORS[i] for i, sv in enumerate(series)}
    cols = panels + ["H0"]
    fig, axes = plt.subplots(len(fields), len(cols), figsize=(3.4 * len(cols), 2.7 * len(fields)),
                             squeeze=False, sharex=True)
    for i, f in enumerate(fields):
        for j, pnl in enumerate(cols):
            ax = axes[i][j]
            for sv in series:
                if pnl == "H0":
                    rs = [r for r in runs if r["field"] == f and r["compressor"].startswith(sv + sep)
                          and r.get("stage:code_entropy_bits") is not None]
                    pts = sorted({(r["eb_value"], r["stage:code_entropy_bits"]) for r in rs})
                else:
                    pts = sorted((r["eb_value"], r["size:bit_rate"]) for r in runs
                                 if r["field"] == f and r["compressor"] == f"{sv}{sep}{pnl}")
                if pts:
                    ax.plot(*zip(*pts), color=color[sv], linewidth=2, marker="o", markersize=4, label=sv)
            ax.set_xscale("log")
            ax.set_yscale("log")
            _plain_log(ax.yaxis)
            _style(ax, "rel bound" if i == len(fields) - 1 else "", "bits/value" if j == 0 else "",
                   f"{f} - {'order-0 code entropy' if pnl == 'H0' else pnl}")
    axes[0][0].invert_xaxis()  # shared x: once inverts all
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("Bits per value vs. bound (loose left, tight right): same quantizer, by predictor",
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    p = out / name
    fig.savefig(p, dpi=130, facecolor="white")
    plt.close(fig)
    return p


def report(db: Path, experiment: str, out: Path, *, baseline: str | None = None, candidate: str | None = None,
           reference: str | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    with ProvenanceStore(db) as store:
        exp = latest_experiment(store, experiment)
        runs = load_runs(store, exp["experiment_id"])
    try:
        spec = yaml.safe_load(exp["spec_yaml"]) or {}
    except yaml.YAMLError:
        spec = {}
    hints = dict(spec.get("report") or {})
    if baseline:
        hints["baseline"] = baseline
    if candidate:
        hints["candidate"] = candidate
    if reference:
        hints["reference"] = reference
    order = [c.get("name") for c in spec.get("compressors", []) if isinstance(c, dict) and c.get("name")]
    for r in runs:
        r["_spec_order"] = order
    files = [out / "runs.csv", out / "summary.md"]
    write_csv(runs, files[0])
    files[1].write_text(summarize(exp, runs, hints))
    files += plot(runs, out, hints)
    return files

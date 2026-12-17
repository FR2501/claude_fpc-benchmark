"""Report section for scan-order experiments (E7).

Compressor names are ``"<predictor> | <backend> | <order>"`` (``report:
{scan_order: true}`` in the experiment). The codes of one predictor are the
same in every order, so the order-0 entropy ``H0`` is shared and the only
thing that changes is what the backend's context model sees.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

SEP = " | "


def _parse(runs: list[dict[str, Any]]):
    idx: dict[tuple, dict[str, Any]] = {}
    preds: list[str] = []
    backends: list[str] = []
    orders: list[str] = []
    for r in runs:
        parts = r["compressor"].split(SEP)
        if len(parts) != 3:
            continue
        p, b, o = parts
        for lst, v in ((preds, p), (backends, b), (orders, o)):
            if v not in lst:
                lst.append(v)
        idx[(r["field"], r["eb_mode"], r["eb_value"], p, b, o)] = r
    return idx, preds, backends, orders


def _h0(idx, f, mode, v, p) -> float | None:
    for (ff, mm, vv, pp, _, _), r in idx.items():
        if (ff, mm, vv, pp) == (f, mode, v, p) and r.get("stage:code_entropy_bits") is not None:
            return float(r["stage:code_entropy_bits"])
    return None


def scan_tables(runs: list[dict[str, Any]]) -> list[str]:
    from fpcbench.report import _table, compressor_order

    runs = sorted(runs, key=lambda r: compressor_order(runs).index(r["compressor"]))
    idx, preds, backends, orders = _parse(runs)
    if not idx:
        return []
    ref = orders[0]
    keys = sorted({(k[0], k[1], k[2]) for k in idx}, key=lambda k: (k[0], k[1], -k[2]))
    out = ["## Scan order", "",
           f"Same codes, serialized in different orders before the backend. Reference order: `{ref}`. "
           "`H0`: order-0 entropy of the codes (bits/value, order-invariant). Order-0 coders (Huffman) must "
           "give the same rate in every order; context coders gain from neighbouring codes being adjacent "
           "in the stream, and `shuffle` removes all such context.", ""]

    # aggregate: rate relative to the reference order, and share of the context gain retained
    rel_rows, ret_rows = [], []
    for p in preds:
        for b in backends:
            rel_cells: list[Any] = [p, b]
            ret_cells: list[Any] = [p, b]
            gains = []
            for o in orders:
                rel, ret = [], []
                for f, mode, v in keys:
                    r0 = idx.get((f, mode, v, p, b, ref))
                    r = idx.get((f, mode, v, p, b, o))
                    h0 = _h0(idx, f, mode, v, p)
                    if not r0 or not r or r0["size:bit_rate"] is None or r["size:bit_rate"] is None:
                        continue
                    rel.append(r["size:bit_rate"] / r0["size:bit_rate"])
                    if h0 is not None and h0 - r0["size:bit_rate"] > 0.05 * h0:
                        ret.append((h0 - r["size:bit_rate"]) / (h0 - r0["size:bit_rate"]))
                        if o == ref:
                            gains.append(1 - r0["size:bit_rate"] / h0)
                rel_cells.append(f"{statistics.median(rel):.3f}" if rel else "-")
                ret_cells.append(f"{statistics.median(ret):.2f}" if ret else "-")
            if all(c == "-" for c in rel_cells[2:]):
                continue
            rel_rows.append(rel_cells)
            ret_cells.insert(2, f"{len(gains)}/{len(keys)}")
            ret_cells.insert(3, f"{statistics.median(gains):.0%}" if gains else "-")
            ret_rows.append(ret_cells)
    out += ["### Rate relative to the reference order", "",
            f"Median over fields and bounds of bits/value in each order divided by bits/value in `{ref}` "
            "(> 1: worse).", ""]
    out.append(_table(["predictor", "backend", *orders], rel_rows))
    out += ["", "### Share of the context gain retained", "",
            f"Context gain = H0 - bits/value. Each cell: median of gain(order) / gain(`{ref}`), over the "
            f"rows where the backend beats H0 by more than 5% in `{ref}` (counted in `rows`; `gain` is the "
            "median saving below H0 there). 1 = as good as the reference, 0 = no better than order-0 "
            "entropy, < 0 = worse than H0.", ""]
    out.append(_table(["predictor", "backend", "rows", "gain", *orders], ret_rows))

    for b in backends:
        for p in preds:
            rows = []
            for f, mode, v in keys:
                cells = {o: idx.get((f, mode, v, p, b, o)) for o in orders}
                vals = {o: r["size:bit_rate"] for o, r in cells.items() if r and r["size:bit_rate"] is not None}
                if not vals:
                    continue
                best = min(vals.values())
                row: list[Any] = [f, f"{mode}={v:g}"]
                for o in orders:
                    x = vals.get(o)
                    row.append("-" if x is None else (f"**{x:.3g}**" if x == best else f"{x:.3g}"))
                h0 = _h0(idx, f, mode, v, p)
                row.append(f"{h0:.3g}" if h0 is not None else "-")
                rows.append(row)
            if rows:
                out += ["", f"### {p} + {b}: bits per value by order", "", "Lowest per row in bold.", ""]
                out.append(_table(["field", "bound", *orders, "H0"], rows))
    return out


def scan_plot(plt, runs: list[dict[str, Any]], out: Path) -> Path | None:
    """Rows: fields. Columns: predictor x backend. Bits/value relative to the
    reference order against the bound; H0 relative to the reference dashed."""
    from fpcbench.report import GRID, SERIES_COLORS, TEXT2, _plain_log, _style, compressor_order

    runs = sorted(runs, key=lambda r: compressor_order(runs).index(r["compressor"]))
    idx, preds, backends, orders = _parse(runs)
    if not idx:
        return None
    ref = orders[0]
    named = [o for o in ("morton", "hilbert", "shuffle") if o in orders]
    color = {ref: SERIES_COLORS[0], **{o: SERIES_COLORS[i + 1] for i, o in enumerate(named)}}
    panels = [(p, b) for b in backends for p in preds if b != "huffman"]
    fields = sorted({k[0] for k in idx})
    fig, axes = plt.subplots(len(fields), len(panels), figsize=(3.3 * len(panels), 2.7 * len(fields)),
                             squeeze=False, sharey="row")
    handles = {}
    for i, f in enumerate(fields):
        bounds = sorted({(k[1], k[2]) for k in idx if k[0] == f}, key=lambda t: -t[1])
        for j, (p, b) in enumerate(panels):
            ax = axes[i][j]
            ax.axhline(1.0, color=GRID, linewidth=1)
            for o in orders:
                pts = []
                for mode, v in bounds:
                    r0, r = idx.get((f, mode, v, p, b, ref)), idx.get((f, mode, v, p, b, o))
                    if r0 and r and r0["size:bit_rate"]:
                        pts.append((v, r["size:bit_rate"] / r0["size:bit_rate"]))
                if not pts:
                    continue
                if o in color:
                    (h,) = ax.plot(*zip(*pts), color=color[o], linewidth=2, marker="o", markersize=4,
                                   label=f"{o} (reference)" if o == ref else o)
                else:
                    (h,) = ax.plot(*zip(*pts), color="#9a9a9a", linewidth=1, label="other axis orders")
                handles.setdefault(h.get_label(), h)
            hp = []
            for mode, v in bounds:
                r0 = idx.get((f, mode, v, p, b, ref))
                h0 = _h0(idx, f, mode, v, p)
                if r0 and h0 is not None and r0["size:bit_rate"]:
                    hp.append((v, h0 / r0["size:bit_rate"]))
            if hp:
                (h,) = ax.plot(*zip(*hp), color=TEXT2, linewidth=1.5, linestyle="--", label="H0 (order-0)")
                handles.setdefault(h.get_label(), h)
            _style(ax, "rel. bound" if i == len(fields) - 1 else "", "rate / reference" if j == 0 else "",
                   f"{f}: {p} + {b}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            _plain_log(ax.yaxis)
            ax.invert_xaxis()
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = out / "scan_order.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


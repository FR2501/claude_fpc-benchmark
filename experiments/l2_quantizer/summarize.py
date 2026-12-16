"""Summarize RESULTS/<field>/{targets.csv,bd_rate.json} into RESULTS/summary.md.

Usage: python summarize.py [RESULTS]   (default: results/, the Lorenzo run)
"""

import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
lines = [f"# L2 quantizer results ({root.name})", "",
         "Bits per value (hyperplane + Huffman + zstd; predictor per the directory) at each PSNR target.",
         "`saving` = rdoq-1-cap1-calibrated vs. linear-sz3conv. `maxerr x` = max abs error, rdoq-cap1 / linear-sz3conv.", "",
         "| field | target dB | linear-sz3conv | linear-calibrated | rdoq-1-calibrated | rdoq-0.5-calibrated | rdoq-1-cap1-calibrated | saving | maxerr x |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
bd_lines = ["", "## BD-rate vs. linear (negative = fewer bits at equal PSNR)", "",
            "| field | rdoq-0.5 | rdoq-1 | rdoq-2 | rdoq-1-cap1 |", "| --- | --- | --- | --- | --- |"]
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    rows = list(csv.DictReader(open(d / "targets.csv")))
    by = {(r["target_psnr"], r["method"]): r for r in rows}
    for t in sorted({r["target_psnr"] for r in rows}, key=float):
        def b(m):
            r = by[(t, m)]
            flag = "" if abs(float(r["psnr"]) - float(t)) < 0.3 else f" ({float(r['psnr']):.1f} dB)"
            return f"{float(r['bits']):.3f}{flag}"
        base, cap = by[(t, "linear-sz3conv")], by[(t, "rdoq-1-cap1-calibrated")]
        sav = 100 * (float(cap["bits"]) / float(base["bits"]) - 1)
        mx = float(cap["max_abs"]) / float(base["max_abs"])
        lines.append(f"| {d.name} | {float(t):.0f} | {b('linear-sz3conv')} | {b('linear-calibrated')} | "
                     f"{b('rdoq-1-calibrated')} | {b('rdoq-0.5-calibrated')} | {b('rdoq-1-cap1-calibrated')} | "
                     f"{sav:+.1f}% | {mx:.2f} |")
    bd = json.loads((d / "bd_rate.json").read_text())
    g = lambda m: f"{bd[f'{d.name}|{m}']:+.1f}%"  # noqa: E731
    bd_lines.append(f"| {d.name} | {g('rdoq-0.5')} | {g('rdoq-1')} | {g('rdoq-2')} | {g('rdoq-1-cap1')} |")
(root / "summary.md").write_text("\n".join(lines + bd_lines) + "\n")
print("\n".join(lines + bd_lines))

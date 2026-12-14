#!/usr/bin/env python3
"""make_stage_gtex.py -- build one stage time/memory figure per GTEx cohort.

Reads ``stage_s<S>.json`` files produced by ``measure_gtex_stages.py`` and
writes ``stage_s<S>_time_memory.{png,pdf}`` in the same visual style as the
WHLBLD ``plot_stage_s753.py`` figure, plus a short Markdown index.

  python bench/r/make_stage_gtex.py \
      --stage-dir results/2026-12-03_gtex_s600/stage
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", default=os.path.join(
        here, "results", "2026-12-03_gtex_s600", "stage"))
    ap.add_argument("--plot-script", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "plot_stage_cohort.py"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    stage_dir = os.path.abspath(args.stage_dir)
    jsons = []
    for name in os.listdir(stage_dir):
        if name.startswith("stage_s") and name.endswith(".json"):
            jsons.append(os.path.join(stage_dir, name))
    jsons.sort(key=lambda p: json.load(open(p, encoding="utf-8"))["samples"])
    if not jsons:
        raise SystemExit("no stage_s*.json under %s" % stage_dir)

    rows = []
    for path in jsons:
        data = json.load(open(path, encoding="utf-8"))
        samples = int(data["samples"])
        out = os.path.join(stage_dir, "stage_s%d_time_memory.png" % samples)
        cmd = [args.python, args.plot_script, "--stage-json", path,
               "--out", out, "--dpi", str(args.dpi)]
        subprocess.run(cmd, check=True)
        rows.append((data, out))

    csv_path = os.path.join(stage_dir, "stage_gtex_s600_summary.csv")
    fields = ["cohort", "S", "genes", "q", "stage", "lof_engine",
              "lof_block", "reps", "seconds", "sd_seconds",
              "peak_gib", "sd_peak"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for data, _out in rows:
            for key in ("outrider", "outsingle", "axo", "axo_tree"):
                if key not in data:
                    continue
                s = data[key]
                w.writerow({
                    "cohort": data.get("cohort", ""), "S": data["samples"],
                    "genes": data["genes"], "q": data["q"], "stage": key,
                    "lof_engine": s.get("lof_engine", ""),
                    "lof_block": s.get("lof_block", ""),
                    "reps": s.get("reps", ""), "seconds": s["seconds"],
                    "sd_seconds": s.get("sd_seconds", ""),
                    "peak_gib": s["peak_gib"],
                    "sd_peak": s.get("sd_peak", ""),
                })
    print("wrote %s" % csv_path)

    readme = os.path.join(stage_dir, "README.md")
    lines = [
        "# GTEx S>600：每阶段耗时 / 峰值内存",
        "",
        "每个队列在全新进程中单独测量 OUTRIDER、OUTSINGLE 和 AXO；",
        "AXO 同时测 brute LOF 与可选的精确 k-d tree LOF，"
        "`lof_block=8`（与 WHLBLD `stage_s753` 基准一致）。",
        "x 轴为阶段耗时（对数），y 轴为该阶段进程峰值 RSS。",
        "",
        "| cohort | S | genes | q | 图 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for data, _out in rows:
        samples = int(data["samples"])
        name = data.get("cohort", "?")
        lines.append(
            "| %s | %d | %s | %d | [PDF](stage_s%d_time_memory.pdf) · "
            "[PNG](stage_s%d_time_memory.png) |"
            % (name, samples, format(int(data["genes"]), ","),
               int(data["q"]), samples, samples))
    lines += ["", "## 阶段测量", "",
              "| cohort | stage | runtime (s) | peak RSS (GiB) | n |",
              "| --- | --- | ---: | ---: | ---: |"]
    for data, _out in rows:
        name = data.get("cohort", "?")
        for key, label in (("outrider", "OUTRIDER"),
                           ("outsingle", "OUTSINGLE"),
                           ("axo", "AXO (brute)"),
                           ("axo_tree", "AXO (tree)")):
            if key not in data:
                continue
            s = data[key]
            lines.append("| %s | %s | %.1f ± %.1f | %.2f ± %.2f | %d |"
                         % (name, label, s["seconds"], s.get("sd_seconds", 0),
                            s["peak_gib"], s.get("sd_peak", 0),
                            int(s.get("reps", 0))))
    lines += ["", "注：AXO 计时在 2026-12-04 的 AXO 语义修正（OUTRIDER pValue +",
              "0.1% devi 窗口）之前测得；修正后窗口更小，耗时只会更低，",
              "因此表中 AXO 数值可视为保守上界。", "",
              "复现：", "", "```bash",
              "python bench/r/measure_gtex_stages.py \\",
              "    --root results/2026-12-03_gtex_s600",
              "python bench/r/make_stage_gtex.py \\",
              "    --stage-dir results/2026-12-03_gtex_s600/stage",
              "```", ""]
    with open(readme, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("wrote %s" % readme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

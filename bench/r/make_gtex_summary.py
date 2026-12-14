#!/usr/bin/env python3
"""make_gtex_summary.py -- summarize the serial S>600 GTEx cohort runs.

Reads the result matrices (not the console log) for significant-event counts,
and the driver's run_meta.tsv / per-cohort log for wall time and iterations.

  python make_gtex_summary.py --root results/2026-12-03_gtex_s600
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

COHORTS = [
    # name, genes, samples, counts file
    ("ADPSBQ", 13675, 648, "cts_ADPSBQ_s648_g13675.tsv.gz"),
    ("ARTTBL", 12768, 653, "cts_ARTTBL_s653_g12768.tsv.gz"),
    ("MSCLSK", 11831, 802, "cts_MSCLSK_s802_g11831.tsv.gz"),
    ("SKINS", 13963, 695, "cts_SKINS_s695_g13963.tsv.gz"),
]


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_sig(path: str, op: str, threshold: float):
    df = pd.read_csv(path, sep="\t", index_col=0)
    arr = df.to_numpy(dtype=np.float64)
    if op == "lt":
        mask = arr < threshold
    elif op == "le":
        mask = arr <= threshold
    else:
        mask = np.abs(arr) >= threshold
    return df, arr, mask


def parse_log(path: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "total": None, "outrider": None, "outsingle": None, "axo": None,
        "write": None, "iterations": None,
    }
    if not os.path.isfile(path):
        return out
    text = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"timings:.*?total=([\d.]+)s", text)
    if m:
        out["total"] = float(m.group(1))
    for stage in ("outrider", "outsingle", "axo", "write"):
        m = re.search(r"\b%s=([\d.]+)s" % stage, text)
        if m:
            out[stage] = float(m.group(1))
    m = re.search(r"OUTRIDER: [\d.]+ s \((\d+) iterations\)", text)
    if m:
        out["iterations"] = int(m.group(1))
    return out


def read_meta(path: str) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(header):
                continue
            row = dict(zip(header, parts))
            rows[row["cohort"]] = row
    return rows


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(
        here, "results", "2026-12-03_gtex_s600"))
    ap.add_argument("--counts-dir", default=os.path.join(
        here, "cts_copy", "gtex_processed"))
    ap.add_argument("--output", default=None,
                    help="markdown path (default: <root>/README.md)")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    output = args.output or os.path.join(root, "README.md")
    meta = read_meta(os.path.join(root, "run_meta.tsv"))

    data_rows: List[str] = []
    run_rows: List[str] = []
    totals = {"outrider": 0, "outsingle": 0, "axo": 0, "union": 0}
    for name, genes, samples, fname in COHORTS:
        q = samples // 5
        lower = name.lower()
        prefix = "%s_q%d" % (lower, q)
        outdir = os.path.join(root, name)
        counts_path = os.path.join(args.counts_dir, fname)
        data_rows.append("| %s | `%s` | %s | %s | `%s` |" % (
            name, fname, format(genes, ","), format(samples, ","),
            md5(counts_path) if os.path.isfile(counts_path) else "—"))

        padj = os.path.join(outdir, prefix + "_outrider_padj.tsv.gz")
        osp = os.path.join(outdir, prefix + "_outsingle_p.tsv.gz")
        axo = os.path.join(outdir, prefix + "_axo.tsv.gz")
        if not all(os.path.isfile(p) for p in (padj, osp, axo)):
            run_rows.append("| %s | %d | %d | — | — | — | — | — |" % (
                name, samples, q))
            continue

        _, _, m1 = count_sig(padj, "lt", 0.05)
        _, _, m2 = count_sig(osp, "lt", 0.01)
        _, _, m3 = count_sig(axo, "le", -2.0)
        union = m1 | m2 | m3
        times = parse_log(os.path.join(root, "logs", prefix + ".log"))
        wall = meta.get(name, {}).get("seconds")
        if wall is not None:
            wall_s = "%ss" % format(int(wall), ",")
        elif times["total"] is not None:
            wall_s = "%.1fs" % times["total"]
        else:
            wall_s = "—"
        rep = os.path.join(outdir, prefix + "_report.html")
        report = "[HTML](%s/%s_report.html)" % (name, prefix) \
            if os.path.isfile(rep) else "—"
        run_rows.append(
            "| %s | %d | %d | %s | %s | %s | %s | %s | %s | %s |" % (
                name, samples, q, wall_s,
                times["iterations"] if times["iterations"] is not None else "—",
                format(int(m1.sum()), ","), format(int(m2.sum()), ","),
                format(int(m3.sum()), ","), format(int(union.sum()), ","),
                report))
        totals["outrider"] += int(m1.sum())
        totals["outsingle"] += int(m2.sum())
        totals["axo"] += int(m3.sum())
        totals["union"] += int(union.sum())

    total_wall = sum(int(row.get("seconds") or 0) for row in meta.values())

    stage_rows: List[str] = []
    for name, _genes, samples, _fname in COHORTS:
        pdf = os.path.join(root, "stage", "stage_s%d_time_memory.pdf" % samples)
        if os.path.isfile(pdf):
            stage_rows.append(
                "| %s | %d | [PDF](stage/stage_s%d_time_memory.pdf) · "
                "[PNG](stage/stage_s%d_time_memory.png) |"
                % (name, samples, samples, samples))
    stage_section = ""
    if stage_rows:
        stage_section = """
## 阶段耗时 / 峰值内存

每个队列在全新进程中单独测量 OUTRIDER、OUTSINGLE 和 AXO（AXO 同时给出
brute LOF 与可选精确 k-d tree LOF，`lof_block=8`）；图为阶段耗时（对数）
对进程峰值 RSS，右侧面板为重复测量的相对标准差。

| cohort | S | 图 |
| --- | ---: | --- |
%s

详见 `stage/README.md`。
""" % "\n".join(stage_rows)

    text = """# GTEx S>600 cohorts：q = S//5 串行全套

对 GTEx cohort 中 S > 600 的 4 个组织，按 `q = S//5` 运行
`outsemble axo`（OUTRIDER + OUTSINGLE + AXO），严格串行、一次一个数据集。
每个数据集都写出 7 个矩阵，并生成事件级 HTML 报告。

## 数据

| cohort | counts | genes | samples | md5 |
| --- | --- | ---: | ---: | --- |
%s

## 运行结果

| cohort | S | q | 墙钟 | OUTRIDER 迭代 | OUTRIDER padj<0.05 | OUTSINGLE p<0.01 | AXO score<=-2 | 并集 | 报告 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
%s

合计：OUTRIDER %s；OUTSINGLE %s；AXO %s；三方法并集 %s 个
(gene, sample) 事件。4 个数据集串行总墙钟约 %.1f min（不含报告生成）。
%s
## 复现

```bash
cd /home/xwj/data/work/outsemble
nohup bash bench/r/run_gtex_s600_serial.sh \\
    > results/2026-12-03_gtex_s600/driver.out 2>&1 &
```

每个数据集一次 `axo`：

```bash
python -m outsemble axo cts_copy/gtex_processed/<counts>.tsv.gz \\
    results/2026-12-03_gtex_s600/<COHORT> \\
    -q <S//5> -t 16 --prefix <cohort>_q<q> --top 0
```

报告脚本：`results/2026-10-27_axo_bench/outsemble_report_fixed.py`
（全局名次 `#N` + within-sample 名次 `s#N`）。

## 说明

- 串行执行，任一时刻只有一个数据集占用 16 线程，避免相互争抢。
- AXO 使用 CLI 默认参数（LOF brute、邻居数 20、`percent=0.1`、seed 0）；
  阶段耗时图另用 `lof_block=8`，与 WHLBLD `stage_s753` 基准对齐。
- 驱动脚本幂等：已有 `<prefix>_axo.tsv.gz` 的数据集会跳过。
- 运行元数据见 `run_meta.tsv`，逐数据集日志见 `logs/`。
- 完整矩阵保留在 meidong 的 `results/2026-12-03_gtex_s600/<COHORT>/`；
  仓库内镜像 4 个 HTML 报告、日志和元数据。
""" % ("\n".join(data_rows), "\n".join(run_rows),
       format(totals["outrider"], ","), format(totals["outsingle"], ","),
       format(totals["axo"], ","), format(totals["union"], ","),
       total_wall / 60.0, stage_section)

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("wrote %s" % output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

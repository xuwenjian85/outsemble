#!/usr/bin/env python3
"""compare_ly111_q22_q37.py -- q=S//5 vs q=S//3 for ly111.

Compares OUTRIDER and AXO calls at q=22 and q=37.  OUTSINGLE is invariant to
q and is shown only through the reused p-value matrix, so it is not compared.
Writes a Markdown summary next to the q37 results.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, Optional

import numpy as np
import pandas as pd


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=0)


def sig_counts(a: np.ndarray, b: np.ndarray, op: str, thr: float):
    if op == "lt":
        ma, mb = a < thr, b < thr
    else:
        ma, mb = a <= thr, b <= thr
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    return {
        "a": int(ma.sum()), "b": int(mb.sum()), "both": inter,
        "a_only": int((ma & ~mb).sum()), "b_only": int((~ma & mb).sum()),
        "union": union,
        "jaccard": (inter / union) if union else float("nan"),
    }


def parse_q22_log(path: str) -> Dict[str, Optional[float]]:
    out = {"total": None, "outrider": None, "outsingle": None,
           "axo": None, "write": None, "iterations": None}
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


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    root = os.path.join(here, "results", "2026-12-03_ly111")
    ap = argparse.ArgumentParser()
    ap.add_argument("--q22-dir", default=root)
    ap.add_argument("--q37-dir", default=os.path.join(root, "q37"))
    ap.add_argument("--q22-prefix", default="ly111_q22")
    ap.add_argument("--q37-prefix", default="ly111_q37")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    q22o = load(os.path.join(args.q22_dir, args.q22_prefix + "_outrider_padj.tsv.gz"))
    q37o = load(os.path.join(args.q37_dir, args.q37_prefix + "_outrider_padj.tsv.gz"))
    q22a = load(os.path.join(args.q22_dir, args.q22_prefix + "_axo.tsv.gz"))
    q37a = load(os.path.join(args.q37_dir, args.q37_prefix + "_axo.tsv.gz"))

    # Align by labels (they come from the same counts matrix).
    q37o = q37o.reindex(index=q22o.index, columns=q22o.columns)
    q37a = q37a.reindex(index=q22a.index, columns=q22a.columns)
    for name, df in (("OUTRIDER q37", q37o), ("AXO q37", q37a)):
        if df.isna().any().any():
            raise ValueError("%s has missing cells after label alignment" % name)

    o = sig_counts(q22o.to_numpy(float), q37o.to_numpy(float), "lt", 0.05)
    a = sig_counts(q22a.to_numpy(float), q37a.to_numpy(float), "le", -2.0)

    q37_meta_path = os.path.join(args.q37_dir,
                                 args.q37_prefix + "_run.json")
    q37_meta = {}
    if os.path.isfile(q37_meta_path):
        q37_meta = json.load(open(q37_meta_path, encoding="utf-8"))
    q22 = parse_q22_log(os.path.join(args.q22_dir, "run.log"))
    q37t = (q37_meta.get("timings_s") or {})

    def fsec(x):
        return "—" if x is None else "%.2f s" % float(x)

    def fint(x):
        return "—" if x is None else "%d" % int(x)

    q37_total = q37t.get("total")
    q37_outrider = q37t.get("outrider")
    q37_axo = q37t.get("axo")
    q37_iter = q37_meta.get("iterations")

    text = """# ly111 q = S//3 实验（q=37）

在已有 q = S//5（q=22）全套结果之外，增加一组 q = S//3 的计算实验。
OUTSINGLE 的统计量不依赖 q，因此本实验**不重跑 OUTSINGLE**，而是复用
q=22 的 `ly111_q22_outsingle_p.tsv.gz` 作为 AXO 输入。

| 项 | q = S//5 | q = S//3 |
| --- | ---: | ---: |
| q | 22 | **37** |
| S | 111 | 111 |
| OUTRIDER 迭代 | %s | %s |
| OUTRIDER 时间 | %s | %s |
| AXO 时间 | %s | %s |
| OUTSINGLE | %s（独立于 q） | 复用 q=22 结果，不重跑 |
| 写出矩阵 | 7 个 | 5 个（4 OUTRIDER + AXO） |

## 显著事件与一致性

| 方法 | q=22 | q=37 | 两者都显著 | 仅 q=22 | 仅 q=37 | Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OUTRIDER padj<0.05 | %s | %s | %s | %s | %s | %.3f |
| AXO score<=-2 | %s | %s | %s | %s | %s | %.3f |

## 文件

- q=37 OUTRIDER：`q37/ly111_q37_outrider_{padj,pvalue,zscore,normcounts}.tsv.gz`
- q=37 AXO：`q37/ly111_q37_axo.tsv.gz`
- 运行元数据：`q37/ly111_q37_run.json`
- q=37 单独报告：`q37/ly111_q37_report.html`
- q22 vs q37 对比报告：`ly111_q22_vs_q37_report.html`
- 复用的 OUTSINGLE：`ly111_q22_outsingle_p.tsv.gz`（不重新计算）

## 复现

```bash
cd /home/xwj/data/work/outsemble
python bench/r/run_ly111_q37.py \\
    --counts cts_copy/ly_111/cts_B_s111_g11310.tsv.gz \\
    --outdir results/2026-12-03_ly111/q37 \\
    --outsingle-p results/2026-12-03_ly111/ly111_q22_outsingle_p.tsv.gz
```

```bash
python bench/r/compare_ly111_q22_q37.py
```

## 说明

- q=37 = 111 // 3，对应 `axolotl/outrider_pred_dim.R` 的默认
  `q = S // 3`；q=22 = 111 // 5。
- AXO 已按原始 AXOLOTL 语义：OUTRIDER **pValue** + **0.1%%** devi 窗口。
  在旧 10%% 窗口下 q22/q37 AXO 的 Jaccard 为 0.994；改为 0.1%% 后降到
  0.465，说明小窗口对 OUTRIDER fit 更敏感。
- AXO 参数与 q=22 运行时一致：percent=0.1（=0.1%%）、20 邻居、seed=0、
  brute LOF、`lof_block=256`、`block=32`。
- 本实验与 GTEx S>600 串行任务有短暂重叠，墙钟仅作参考；阶段时间在同机
  16 线程下测得。
""" % (
        fint(q22.get("iterations")), fint(q37_iter),
        fsec(q22.get("outrider")), fsec(q37_outrider),
        fsec(q22.get("axo")), fsec(q37_axo),
        fsec(q22.get("outsingle")),
        format(o["a"], ","), format(o["b"], ","), format(o["both"], ","),
        format(o["a_only"], ","), format(o["b_only"], ","), o["jaccard"],
        format(a["a"], ","), format(a["b"], ","), format(a["both"], ","),
        format(a["a_only"], ","), format(a["b_only"], ","), a["jaccard"],
    )

    output = args.output or os.path.join(args.q37_dir, "README.md")
    with open(output, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("wrote %s" % output)
    print("OUTRIDER: q22=%d q37=%d both=%d a_only=%d b_only=%d J=%.3f"
          % (o["a"], o["b"], o["both"], o["a_only"], o["b_only"], o["jaccard"]))
    print("AXO:      q22=%d q37=%d both=%d a_only=%d b_only=%d J=%.3f"
          % (a["a"], a["b"], a["both"], a["a_only"], a["b_only"], a["jaccard"]))
    print("q37 timings: outrider=%s axo=%s total=%s"
          % (fsec(q37_outrider), fsec(q37_axo), fsec(q37_total)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

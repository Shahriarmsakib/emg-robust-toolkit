#!/usr/bin/env python3
"""Summarise the extended suite (results/extended/) against the paper sweep
(results/), writing report/extended_summary.csv and report/extended_table.{md,tex}.

    python scripts/make_extended_report.py

Needs only pandas. For every model x user it reports:
  - single-channel dropout: % change per channel, range, worst three channels
  - combined fault (2-channel dropout + alpha 0.3 noise): % change vs the sum of
    the two single effects from the paper sweep (same seeds)
  - per-channel gain g_c ~ U(a, 1): mean and SD over seeds vs uniform scaling by a
All % changes are against that model and user's clean baseline, as in make_report.py.
"""
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MODEL_NAME = {"neuropose": "NeuroPose", "vemg2pose": "vemg2pose"}


def pct(x, clean):
    return 100 * (x - clean) / clean


def summarise(ext, paper):
    clean = paper.loc[paper.perturbation == "baseline", "landmark_mm"].item()
    rows = []

    sc = ext[ext.perturbation == "single_channel"]
    for r in sc.itertuples():
        rows.append(dict(analysis="single_channel", level="k=1", channel=int(r.value), seed=None,
                         pct=pct(r.landmark_mm, clean)))

    for r in ext[ext.perturbation == "combined"].itertuples():
        def single(p):
            return paper[(paper.perturbation == p) & (paper.level == "moderate")
                         & (paper.seed == r.seed)].landmark_mm.item()
        rows.append(dict(analysis="combined", level="moderate", channel=None, seed=int(r.seed),
                         pct=pct(r.landmark_mm, clean), noise_alone=pct(single("noise"), clean),
                         dropout_alone=pct(single("dropout"), clean)))

    for r in ext[ext.perturbation == "channel_gain"].itertuples():
        uniform = paper[(paper.perturbation == "amplitude") & (paper.level == r.level)].landmark_mm.item()
        rows.append(dict(analysis="channel_gain", level=r.level, channel=None, seed=int(r.seed),
                         pct=pct(r.landmark_mm, clean), uniform_scaling=pct(uniform, clean)))
    return pd.DataFrame(rows)


def main():
    long, table = [], []
    for f in sorted((REPO / "results" / "extended").glob("extended_*_user*.csv")):
        model, user = re.match(r"extended_(.+)_user(\d+)", f.stem).groups()
        paper = pd.read_csv(REPO / "results" / f"final_{model}_user{user}.csv")
        ext = pd.read_csv(f)
        if not {"single_channel", "combined", "channel_gain"} <= set(ext.perturbation):
            print(f"skipping {f.name}: incomplete (sweep still running?)")
            continue
        s = summarise(ext, paper)
        s.insert(0, "user", f"U{user}")
        s.insert(0, "model", model)
        long.append(s)

        sc = s[s.analysis == "single_channel"].sort_values("pct", ascending=False)
        cb = s[s.analysis == "combined"]
        gs = s[(s.analysis == "channel_gain") & (s.level == "severe")]
        summed = (cb.noise_alone + cb.dropout_alone).mean()
        table.append({
            "Model": MODEL_NAME.get(model, model), "User": f"U{user}",
            "1-ch range (%)": f"{sc.pct.min():+.1f} to {sc.pct.max():+.1f}",
            "Worst channels": ", ".join(str(int(c)) for c in sc.channel[:3]),
            "Combined (%)": f"{cb.pct.mean():+.1f}",
            "Sum of singles (%)": f"{summed:+.1f}",
            "Ratio": f"{cb.pct.mean() / summed:.2f}",
            "Per-ch. gain, a=0.25 (%)": f"{gs.pct.mean():+.1f} ± {gs.pct.std():.1f}",
            "Uniform ×0.25 (%)": f"{gs.uniform_scaling.iloc[0]:+.1f}",
        })

    out = REPO / "report"
    out.mkdir(exist_ok=True)
    pd.concat(long, ignore_index=True).to_csv(out / "extended_summary.csv", index=False)
    t = pd.DataFrame(table)
    md = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    (out / "extended_table.md").write_text("\n".join(md) + "\n")
    esc = lambda x: str(x).replace("%", r"\%").replace("±", r"$\pm$").replace("×", r"$\times$")
    tex = [r"\begin{tabular}{ll" + "r" * (len(t.columns) - 2) + "}", r"\toprule",
           " & ".join(esc(c) for c in t.columns) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(x) for x in r) + r" \\" for r in t.itertuples(index=False)]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "extended_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

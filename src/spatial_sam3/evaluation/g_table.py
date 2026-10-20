"""Gap closure G (SPEC A1) on the official-split Agent sample, plus A1b, A2, S1 and B-G3.

  G = (gIoU_method - gIoU_SAM3) / (gIoU_Agent - gIoU_SAM3)

on the identical sample (`data/agent_sample.csv`, 200 spatial expressions per RefCOCO/+/g
split, seed 0; only expressions with a finished Agent session), per split and pooled. 95% CIs:
paired bootstrap over expressions (2,000 resamples, seed 0; pooled rows resample within each
split); G resamples whose denominator is <= 0.01 are dropped and their share is reported.

  A1b  gIoU on ordinal + relative expressions, union of the 8 full RefCOCO/+/g splits: Δ vs SAM3 >= +0.05
  A2   Ref-L4 spatial subset (val + test): box gIoU strictly above SAM3 (mask gIoU on COCO rows secondary)
  S1   median single-stream latency on data/latency_sample.csv: Agent / method >= 5
  B-G3 SAM3-Sp latency within 1.5x of SAM3

Inputs: results/official/<benchmark>/<method>.json, results/official/agent_sample.json,
results/official/latency_<method>.json. Writes results/official/g_table.{md,json}.

    python -m spatial_sam3.evaluation.g_table
"""

import json
import math

import numpy as np
import pandas as pd

from spatial_sam3.evaluation.benchmarks import BENCHMARKS, REFCOCO_BENCHMARKS
from spatial_sam3.evaluation.summary import _method_order, render_table
from spatial_sam3.paths import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "official"
BASE, AGENT = "sam3", "sam3-agent"
N_BOOT = 2000
SEED = 0
MIN_DEN = 0.01
G_TARGET, A1B_TARGET, S1_TARGET, BG3_LIMIT = 0.70, 0.05, 5.0, 1.5


def method_records(bench: str, method: str) -> pd.DataFrame | None:
    path = OUT_DIR / bench / f"{method}.json"
    if not path.exists():
        return None
    return pd.DataFrame(json.loads(path.read_text())["records"])


def _ci(values) -> list[float]:
    v = np.asarray(values, dtype=float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [math.nan, math.nan]


def gap_closure(groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]], rng) -> dict:
    """groups: per stratum (method, sam3, agent) IoU arrays over the same expressions."""
    m, s, a = (np.concatenate([g[i] for g in groups]) for i in range(3))
    den = a.mean() - s.mean()
    boot, kept = [], 0
    for _ in range(N_BOOT):
        idx = [rng.integers(0, len(g[0]), len(g[0])) for g in groups]
        mb, sb, ab = (np.concatenate([g[i][j] for g, j in zip(groups, idx)]) for i in range(3))
        d = ab.mean() - sb.mean()
        if d > MIN_DEN:
            boot.append((mb.mean() - sb.mean()) / d)
            kept += 1
    return {
        "n": len(m),
        "method gIoU": float(m.mean()),
        "SAM3 gIoU": float(s.mean()),
        "Agent gIoU": float(a.mean()),
        "Agent − SAM3": float(den),
        "G": float((m.mean() - s.mean()) / den) if den > MIN_DEN else math.nan,
        "G 95% CI": _ci(boot),
        "resamples kept": kept / N_BOOT,
    }


def paired_delta(m: np.ndarray, s: np.ndarray, rng) -> dict:
    idx = rng.integers(0, len(m), (N_BOOT, len(m)))
    boot = (m[idx] - s[idx]).mean(1)
    return {"n": len(m), "method gIoU": float(m.mean()), "SAM3 gIoU": float(s.mean()),
            "Δ": float(m.mean() - s.mean()), "Δ 95% CI": _ci(boot)}


def sample_frame() -> pd.DataFrame | None:
    path = OUT_DIR / "agent_sample.json"
    if not path.exists():
        return None
    agent = pd.DataFrame(json.loads(path.read_text())["records"])
    if agent.empty:
        return None
    return agent[["benchmark", "sent_id", "relation", "iou"]].rename(columns={"iou": AGENT})


def _join(agent: pd.DataFrame, methods) -> pd.DataFrame:
    out = []
    for b in REFCOCO_BENCHMARKS:
        a = agent[agent["benchmark"] == b.name].set_index("sent_id")
        for m in methods:
            rec = method_records(b.name, m)
            a[m] = rec.set_index("sent_id").loc[a.index, "iou"] if rec is not None else math.nan
        out.append(a.reset_index())
    return pd.concat(out, ignore_index=True)


def _fmt_g(g: dict) -> str:
    if math.isnan(g["G"]):
        return f"n/a (Agent − SAM3 = {g['Agent − SAM3']:+.3f})"
    lo, hi = g["G 95% CI"]
    kept = "" if g["resamples kept"] >= 0.95 else f" ({g['resamples kept']:.0%} resamples kept)"
    return f"{g['G']:.2f} [{lo:.2f}, {hi:.2f}]{kept}"


def main() -> None:
    rng = np.random.default_rng(SEED)
    # Every method with results on all 8 RefCOCO/+/g splits (registry order), except the baseline.
    found = {p.stem for b in REFCOCO_BENCHMARKS for p in (OUT_DIR / b.name).glob("*.json") if p.stem != "table"}
    methods = [m for m in _method_order(found) if m != BASE
               and all((OUT_DIR / b.name / f"{m}.json").exists() for b in REFCOCO_BENCHMARKS)]
    out: dict = {"methods": methods, "config": {"n_boot": N_BOOT, "seed": SEED, "min_denominator": MIN_DEN}}
    intro = "\n\n".join(p.strip() for p in __doc__.split("\n\n")[1:4])  # formula, sample/CI, other criteria
    md = ["# Gap closure G (SPEC A1), A1b, A2, S1", "", intro, ""]

    agent = sample_frame()
    if agent is not None:
        df = _join(agent, (BASE, *methods))
        done = df.groupby("benchmark").size()
        out["agent_sessions"] = {b.name: int(done.get(b.name, 0)) for b in REFCOCO_BENCHMARKS}
        verdict = {}
        out["G"] = {}
        for m in methods:
            per = {}
            for b in REFCOCO_BENCHMARKS:
                g = df[df["benchmark"] == b.name]
                if len(g):
                    per[b.name] = gap_closure([(g[m].to_numpy(), g[BASE].to_numpy(), g[AGENT].to_numpy())], rng)
            strata = [(g[m].to_numpy(), g[BASE].to_numpy(), g[AGENT].to_numpy()) for _, g in df.groupby("benchmark")]
            per["pooled"] = gap_closure(strata, rng)
            for rel_name, rels in (("absolute", ("absolute",)), ("ordinal", ("ordinal",)), ("relative", ("relative",)),
                                   ("ordinal+relative", ("ordinal", "relative"))):
                sub = df[df["relation"].isin(rels)]
                strata = [(g[m].to_numpy(), g[BASE].to_numpy(), g[AGENT].to_numpy()) for _, g in sub.groupby("benchmark")]
                per[f"pooled {rel_name}"] = gap_closure(strata, rng)
            out["G"][m] = per
            splits = [per[b.name] for b in REFCOCO_BENCHMARKS if b.name in per]
            verdict[m] = len(splits) == len(REFCOCO_BENCHMARKS) and all(g["G"] >= G_TARGET for g in splits)
        out["A1 pass"] = verdict

        rows = []
        for key in [b.name for b in REFCOCO_BENCHMARKS] + ["pooled", "pooled absolute", "pooled ordinal",
                                                             "pooled relative", "pooled ordinal+relative"]:
            ref = next((out["G"][m][key] for m in methods if key in out["G"][m]), None)
            if ref is None:
                continue
            row = {"split": key, "n": ref["n"], "SAM3": ref["SAM3 gIoU"], "Agent": ref["Agent gIoU"],
                   "Agent − SAM3": ref["Agent − SAM3"]}
            for m in methods:
                row[m] = out["G"][m][key]["method gIoU"]
            for m in methods:
                row[f"G {m} [95% CI]"] = _fmt_g(out["G"][m][key])
            rows.append(row)
        total = int(done.sum())
        md += [f"## A1 — gap closure on the Agent sample ({total} / {200 * len(REFCOCO_BENCHMARKS)} sessions)", "",
               f"gIoU on the sample; G target ≥ {G_TARGET} on every split.", "",
               render_table(pd.DataFrame(rows, dtype=object)),
               "A1 verdict: " + ", ".join(f"{m} {'PASS' if v else 'FAIL'}" for m, v in verdict.items()), ""]

    # A1b: full splits, ordinal + relative union
    a1b_rows = []
    out["A1b"] = {}
    base = pd.concat([method_records(b.name, BASE).assign(benchmark=b.name) for b in REFCOCO_BENCHMARKS])
    base = base[base["relation"].isin(("ordinal", "relative"))].set_index(["benchmark", "sent_id"])
    for m in methods:
        rec = pd.concat([method_records(b.name, m).assign(benchmark=b.name) for b in REFCOCO_BENCHMARKS])
        rec = rec.set_index(["benchmark", "sent_id"]).loc[base.index]
        d = paired_delta(rec["iou"].to_numpy(), base["iou"].to_numpy(), rng)
        out["A1b"][m] = d | {"pass": d["Δ"] >= A1B_TARGET}
        a1b_rows.append({"method": m, "n": d["n"], "gIoU": d["method gIoU"], "SAM3": d["SAM3 gIoU"], "Δ": d["Δ"],
                         "Δ 95% CI": f"[{d['Δ 95% CI'][0]:+.3f}, {d['Δ 95% CI'][1]:+.3f}]",
                         "verdict": "PASS" if d["Δ"] >= A1B_TARGET else "FAIL"})
    md += [f"## A1b — ordinal + relative, union of the 8 full RefCOCO/+/g splits (target Δ ≥ +{A1B_TARGET})", "",
           render_table(pd.DataFrame(a1b_rows, dtype=object)), ""]

    # A2: Ref-L4 spatial
    refl4 = [b for b in BENCHMARKS.values() if b.is_refl4]
    a2_rows = []
    out["A2 Ref-L4"] = {}
    for m in methods:
        if not all((OUT_DIR / b.name / f"{m}.json").exists() for b in refl4):
            continue
        res = {}
        for name, benches in [(b.name, [b]) for b in refl4] + [("val+test", refl4)]:
            s = pd.concat([method_records(b.name, BASE).assign(benchmark=b.name) for b in benches]).set_index(["benchmark", "ann_id"])
            r = pd.concat([method_records(b.name, m).assign(benchmark=b.name) for b in benches]).set_index(["benchmark", "ann_id"]).loc[s.index]
            box = paired_delta(r["box_iou"].to_numpy(), s["box_iou"].to_numpy(), rng)
            coco = s["mask_iou"].notna().to_numpy()
            mask = paired_delta(r["mask_iou"].to_numpy()[coco].astype(float), s["mask_iou"].to_numpy()[coco].astype(float), rng)
            res[name] = {"box": box, "mask": mask}
            a2_rows.append({"method": m, "Ref-L4": name, "n": box["n"], "box gIoU": box["method gIoU"], "SAM3": box["SAM3 gIoU"],
                            "Δ box": box["Δ"], "Δ box 95% CI": f"[{box['Δ 95% CI'][0]:+.3f}, {box['Δ 95% CI'][1]:+.3f}]",
                            "Δ mask (COCO rows)": mask["Δ"], "above SAM3": "yes" if box["Δ"] > 0 else "no"})
        out["A2 Ref-L4"][m] = res
    if a2_rows:
        md += ["## A2 (Ref-L4 part) — spatial subset, box gIoU (strictly above SAM3 required)", "",
               render_table(pd.DataFrame(a2_rows, dtype=object)), ""]
    other_rows = []
    others = [b for b in BENCHMARKS.values() if not b.is_refl4 and b not in REFCOCO_BENCHMARKS]
    for b in others:  # custom / synthetic test sets, mask gIoU
        s = method_records(b.name, BASE)
        if s is None:
            continue
        s = s.set_index(b.id_column)
        for m in methods:
            r = method_records(b.name, m)
            if r is None:
                continue
            d = paired_delta(r.set_index(b.id_column).loc[s.index, "iou"].to_numpy(), s["iou"].to_numpy(), rng)
            out.setdefault("A2 other", {}).setdefault(m, {})[b.name] = d
            other_rows.append({"method": m, "benchmark": b.name, "n": d["n"], "gIoU": d["method gIoU"], "SAM3": d["SAM3 gIoU"],
                               "Δ": d["Δ"], "Δ 95% CI": f"[{d['Δ 95% CI'][0]:+.3f}, {d['Δ 95% CI'][1]:+.3f}]",
                               "above SAM3": "yes" if d["Δ"] > 0 else "no"})
    if other_rows:
        md += ["## A2 (other sets) — gIoU strictly above SAM3 required", "",
               render_table(pd.DataFrame(other_rows, dtype=object)), ""]

    # S1 / B-G3: latency on the identical sample
    lat = {}
    for p in OUT_DIR.glob("latency_*.json"):
        res = json.loads(p.read_text())
        rec = pd.DataFrame(res["records"])
        col = "total" if "total" in rec else "seconds"
        lat[res["method"]] = rec.set_index(["dataset", "sent_id"])[col]
    s1_rows = []
    out["S1"] = {}
    for m in methods:
        if m not in lat:
            continue
        row = {"method": m, "median (ms)": 1000 * float(lat[m].median()), "vs SAM3": float(lat[m].median() / lat[BASE].median())}
        if m == "sam3sp":
            row["B-G3 (≤ 1.5× SAM3)"] = "PASS" if row["vs SAM3"] <= BG3_LIMIT else "FAIL"
        if AGENT in lat:
            keys = lat[AGENT].index.intersection(lat[m].index)
            ratio = float(lat[AGENT].loc[keys].median() / lat[m].loc[keys].median())
            row.update({"n (both timed)": len(keys), "Agent median (s)": float(lat[AGENT].loc[keys].median()),
                        "speed-up (Agent / method)": ratio, "S1 (≥ 5×)": "PASS" if ratio >= S1_TARGET else "FAIL"})
        out["S1"][m] = row
        s1_rows.append(row)
    if s1_rows:
        md += ["## S1 / B-G3 — median single-stream latency on `data/latency_sample.csv` (1 V100)", "",
               render_table(pd.DataFrame(s1_rows, dtype=object)), ""]
    (OUT_DIR / "g_table.json").write_text(json.dumps(out, indent=1))
    (OUT_DIR / "g_table.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

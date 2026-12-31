"""Gap closure G on the official-split Agent sample, and the other targets we set in advance.

  G = (gIoU_method - gIoU_SAM3) / (gIoU_Agent - gIoU_SAM3)

on the identical sample (`data/agent_sample.csv`, 200 spatial expressions per RefCOCO/+/g
split, seed 0; only expressions with a finished Agent session), per split and pooled. 95% CIs:
paired bootstrap over expressions (2,000 resamples, seed 0; pooled rows resample within each
split); G resamples whose denominator is <= 0.01 are dropped and their share is reported.

- Gap closure: per split G >= 0.70 where the Agent's gain over SAM3 on the split sample is > 0.02,
  otherwise method gIoU >= Agent gIoU on that sample; and pooled G >= 0.70
- Ordinal + relative: gIoU on the union of the 8 full RefCOCO/+/g splits, Δ vs SAM3 >= +0.05
- Ref-L4, spatial subset (val + test): box gIoU strictly above SAM3 (mask gIoU on COCO rows secondary)
- Speed: median single-stream latency on data/latency_sample.csv, Agent / method >= 5
- SAM3-Sp overhead: latency within 1.5x of SAM3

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
BASE, AGENT, AGENT27 = "sam3", "sam3-agent", "sam3-agent-27b"
N_BOOT = 2000
SEED = 0
MIN_DEN = 0.01
G_TARGET, ORD_REL_TARGET, SPEEDUP_TARGET, OVERHEAD_LIMIT = 0.70, 0.05, 5.0, 1.5
AGENT_GAIN_MIN = 0.02  # below this Agent gain over SAM3, compare with the Agent directly


def _fmt_check(c: dict) -> str:
    if math.isnan(c["value"]):
        value = "n/a"
    elif c["rule"].startswith("method"):
        value = f"Δ vs Agent {c['value']:+.3f}"
    else:
        value = f"G {c['value']:.2f}"
    return f"{value} {'PASS' if c['pass'] else 'FAIL'}"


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
    md = ["# Gap closure G and the other targets", "", intro, ""]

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
            # Per split, G >= 0.70 where the Agent's gain
            # over SAM3 on the split sample is > AGENT_GAIN_MIN, else method gIoU >= Agent gIoU;
            # and pooled G >= 0.70.
            checks = {}
            for b in REFCOCO_BENCHMARKS:
                g = per.get(b.name)
                if g is None:
                    checks[b.name] = {"rule": "no Agent data", "value": math.nan, "pass": False}
                elif g["Agent − SAM3"] > AGENT_GAIN_MIN:
                    checks[b.name] = {"rule": f"G ≥ {G_TARGET}", "value": g["G"], "pass": g["G"] >= G_TARGET}
                else:
                    diff = g["method gIoU"] - g["Agent gIoU"]
                    checks[b.name] = {"rule": "method ≥ Agent (Agent gain ≤ 0.02)", "value": diff, "pass": diff >= 0}
            pooled = per["pooled"]
            checks["pooled"] = {"rule": f"pooled G ≥ {G_TARGET}", "value": pooled["G"], "pass": pooled["G"] >= G_TARGET}
            verdict[m] = checks
        out["gap closure checks"] = verdict
        out["gap closure pass"] = {m: all(c["pass"] for c in checks.values()) for m, checks in verdict.items()}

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
        md += [f"## Gap closure on the Agent sample ({total} / {200 * len(REFCOCO_BENCHMARKS)} sessions)", "",
               "gIoU on the sample (identical expressions for every method), G per split and pooled; "
               "the target is applied in the verdict table below.", "",
               render_table(pd.DataFrame(rows, dtype=object)),
               "### Gap closure target (per split G ≥ 0.70 where the Agent's gain over SAM3 is > 0.02, "
               "otherwise method gIoU ≥ Agent gIoU; and pooled G ≥ 0.70)", "",
               render_table(pd.DataFrame(
                   [{"check": key, "rule": next(iter(verdict.values()))[key]["rule"],
                     **{m: _fmt_check(c[key]) for m, c in verdict.items()}}
                    for key in [b.name for b in REFCOCO_BENCHMARKS] + ["pooled"]]
                   + [{"check": "overall", "rule": "all checks",
                       **{m: "PASS" if out["gap closure pass"][m] else "FAIL" for m in verdict}}],
                   dtype=object)),
               ""]
        # Where Agent ≤ SAM3 (G undefined), the informative comparison is method vs Agent directly.
        vs_rows = []
        out["vs Agent"] = {}
        for key, sub in [(b.name, df[df["benchmark"] == b.name]) for b in REFCOCO_BENCHMARKS] + [("pooled", df)]:
            row = {"split": key, "n": len(sub)}
            for m in methods:
                d = paired_delta(sub[m].to_numpy(), sub[AGENT].to_numpy(), rng)
                out["vs Agent"].setdefault(m, {})[key] = d
                row[f"{m} − Agent [95% CI]"] = f"{d['Δ']:+.3f} [{d['Δ 95% CI'][0]:+.3f}, {d['Δ 95% CI'][1]:+.3f}]"
            vs_rows.append(row)
        md += ["### Method − Agent gIoU on the same sample (paired bootstrap)", "",
               render_table(pd.DataFrame(vs_rows, dtype=object)), ""]
        # Per relation type on the Agent sample: every method incl. SAM3 and the Agent, pooled per relation type.
        relation_rows = []
        out["Agent sample per relation type"] = {}
        for m in (BASE, *methods, AGENT):
            row = {"method": m}
            for rel in ("spatial", "absolute", "ordinal", "relative"):
                sub = df if rel == "spatial" else df[df["relation"] == rel]
                row[f"pooled {rel}"] = float(sub[m].mean())
            for b in REFCOCO_BENCHMARKS:
                row[b.name] = float(df.loc[df["benchmark"] == b.name, m].mean())
            out["Agent sample per relation type"][m] = row
            relation_rows.append(row)
        sizes = {"method": "n", **{f"pooled {rel}": int(len(df) if rel == "spatial" else (df["relation"] == rel).sum())
                                   for rel in ("spatial", "absolute", "ordinal", "relative")},
                 **{b.name: int((df["benchmark"] == b.name).sum()) for b in REFCOCO_BENCHMARKS}}
        md += ["### gIoU per relation type on the Agent sample (all methods, identical expressions)", "",
               render_table(pd.DataFrame([sizes, *relation_rows], dtype=object)), ""]

    # Full splits, ordinal + relative union
    ord_rel_rows = []
    out["ordinal + relative"] = {}
    base = pd.concat([method_records(b.name, BASE).assign(benchmark=b.name) for b in REFCOCO_BENCHMARKS])
    base = base[base["relation"].isin(("ordinal", "relative"))].set_index(["benchmark", "sent_id"])
    for m in methods:
        rec = pd.concat([method_records(b.name, m).assign(benchmark=b.name) for b in REFCOCO_BENCHMARKS])
        rec = rec.set_index(["benchmark", "sent_id"]).loc[base.index]
        d = paired_delta(rec["iou"].to_numpy(), base["iou"].to_numpy(), rng)
        out["ordinal + relative"][m] = d | {"pass": d["Δ"] >= ORD_REL_TARGET}
        ord_rel_rows.append({"method": m, "n": d["n"], "gIoU": d["method gIoU"], "SAM3": d["SAM3 gIoU"], "Δ": d["Δ"],
                         "Δ 95% CI": f"[{d['Δ 95% CI'][0]:+.3f}, {d['Δ 95% CI'][1]:+.3f}]",
                         "verdict": "PASS" if d["Δ"] >= ORD_REL_TARGET else "FAIL"})
    md += [f"## Ordinal + relative, union of the 8 full RefCOCO/+/g splits (target Δ ≥ +{ORD_REL_TARGET})", "",
           render_table(pd.DataFrame(ord_rel_rows, dtype=object)), ""]

    # Ref-L4 spatial
    refl4 = [b for b in BENCHMARKS.values() if b.is_refl4]
    refl4_rows = []
    out["Ref-L4"] = {}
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
            refl4_rows.append({"method": m, "Ref-L4": name, "n": box["n"], "box gIoU": box["method gIoU"], "SAM3": box["SAM3 gIoU"],
                            "Δ box": box["Δ"], "Δ box 95% CI": f"[{box['Δ 95% CI'][0]:+.3f}, {box['Δ 95% CI'][1]:+.3f}]",
                            "Δ mask (COCO rows)": mask["Δ"], "above SAM3": "yes" if box["Δ"] > 0 else "no"})
        out["Ref-L4"][m] = res
    if refl4_rows:
        md += ["## Ref-L4 — spatial subset, box gIoU (strictly above SAM3 required)", "",
               render_table(pd.DataFrame(refl4_rows, dtype=object)), ""]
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
            out.setdefault("other sets", {}).setdefault(m, {})[b.name] = d
            other_rows.append({"method": m, "benchmark": b.name, "n": d["n"], "gIoU": d["method gIoU"], "SAM3": d["SAM3 gIoU"],
                               "Δ": d["Δ"], "Δ 95% CI": f"[{d['Δ 95% CI'][0]:+.3f}, {d['Δ 95% CI'][1]:+.3f}]",
                               "above SAM3": "yes" if d["Δ"] > 0 else "no"})
    if other_rows:
        md += ["## Other sets — gIoU strictly above SAM3 required", "",
               render_table(pd.DataFrame(other_rows, dtype=object)), ""]

    # Latency on the identical sample
    lat = {}
    for p in OUT_DIR.glob("latency_*.json"):
        res = json.loads(p.read_text())
        rec = pd.DataFrame(res["records"])
        col = "total" if "total" in rec else "seconds"
        lat[res["method"]] = rec.set_index(["dataset", "sent_id"])[col]
    latency_rows = []
    out["latency"] = {}
    for m in methods:
        if m not in lat:
            continue
        row = {"method": m, "median (ms)": 1000 * float(lat[m].median()), "vs SAM3": float(lat[m].median() / lat[BASE].median())}
        if m == "sam3sp":
            row["≤ 1.5× SAM3"] = "PASS" if row["vs SAM3"] <= OVERHEAD_LIMIT else "FAIL"
        if AGENT in lat:
            keys = lat[AGENT].index.intersection(lat[m].index)
            ratio = float(lat[AGENT].loc[keys].median() / lat[m].loc[keys].median())
            row.update({"n (both timed)": len(keys), "Agent median (s)": float(lat[AGENT].loc[keys].median()),
                        "method / Agent": 1 / ratio, "speed-up (Agent / method)": ratio,
                        "≤ 1/5 of the Agent": "PASS" if ratio >= SPEEDUP_TARGET else "FAIL"})
        out["latency"][m] = row
        latency_rows.append(row)
    if latency_rows:
        md += ["## Median single-stream latency on `data/latency_sample.csv` (1 V100)", "",
               render_table(pd.DataFrame(latency_rows, dtype=object)), ""]
    if agent is not None:
        sa_md, sa_out = stronger_agent_section(df, methods, lat)
        md += sa_md
        if sa_out:
            out["stronger Agent"] = sa_out
    (OUT_DIR / "g_table.json").write_text(json.dumps(out, indent=1))
    (OUT_DIR / "g_table.md").write_text("\n".join(md))
    print("\n".join(md))


def stronger_agent_section(df: pd.DataFrame, methods: list[str], lat: dict) -> tuple[list[str], dict]:
    """G and method − Agent against the Qwen3.8-27B Agent (`agent_sample_27b.json`) on the expressions
    it has finished. Informational: the targets above refer to the 8B Agent. Own RNG
    (seed SEED), so adding this section leaves every CI above unchanged."""
    path = OUT_DIR / "agent_sample_27b.json"
    if not path.exists():
        return [], {}
    rec = pd.DataFrame(json.loads(path.read_text())["records"])
    if rec.empty:
        return [], {}
    rng = np.random.default_rng(SEED)
    strong = rec[["benchmark", "sent_id", "iou"]].rename(columns={"iou": AGENT27})
    d = df.merge(strong, on=["benchmark", "sent_id"], how="inner", validate="one_to_one")
    out: dict = {"sessions": int(len(d)), "G": {}, "vs Agent": {}}
    keys = [(b.name, d[d["benchmark"] == b.name]) for b in REFCOCO_BENCHMARKS]
    keys += [("pooled", d)] + [(f"pooled {r}", d[d["relation"].isin(rels)]) for r, rels in
                               (("absolute", ("absolute",)), ("ordinal", ("ordinal",)), ("relative", ("relative",)),
                                ("ordinal+relative", ("ordinal", "relative")))]
    rows = []
    for key, sub in keys:
        if not len(sub):
            continue
        row = {"split": key, "n": len(sub), "SAM3": float(sub[BASE].mean()), "Agent 8B": float(sub[AGENT].mean()),
               "Agent 27B": float(sub[AGENT27].mean())}
        for m in methods:
            strata = [(g[m].to_numpy(), g[BASE].to_numpy(), g[AGENT27].to_numpy()) for _, g in sub.groupby("benchmark")]
            g = gap_closure(strata, rng)
            delta = paired_delta(sub[m].to_numpy(), sub[AGENT27].to_numpy(), rng)
            out["G"].setdefault(m, {})[key] = g
            out["vs Agent"].setdefault(m, {})[key] = delta
            row[f"G {m} [95% CI]"] = _fmt_g(g)
            row[f"{m} − Agent 27B"] = f"{delta['Δ']:+.3f} [{delta['Δ 95% CI'][0]:+.3f}, {delta['Δ 95% CI'][1]:+.3f}]"
        rows.append(row)
    md = [f"## Stronger Agent: Qwen3.8-27B (4-bit) on the same sample ({len(d)} / {len(df)} sessions)", "",
          "Informational (the targets above refer to the 8B Agent, Qwen3-VL-8B-Thinking). G = (method − SAM3) / "
          "(Agent 27B − SAM3) on the expressions the 27B Agent has finished; same bootstrap as above, own RNG.", "",
          render_table(pd.DataFrame(rows, dtype=object)), ""]
    if AGENT27 in lat:
        s1 = []
        for m in methods:
            if m not in lat:
                continue
            both = lat[AGENT27].index.intersection(lat[m].index)
            ratio = float(lat[AGENT27].loc[both].median() / lat[m].loc[both].median())
            s1.append({"method": m, "n (both timed)": len(both), "method median (ms)": 1000 * float(lat[m].loc[both].median()),
                       "Agent 27B median (s)": float(lat[AGENT27].loc[both].median()), "speed-up (Agent 27B / method)": ratio})
        out["latency"] = s1
        md += ["### Single-stream latency vs the 27B Agent (`data/latency_sample.csv`)", "", render_table(pd.DataFrame(s1, dtype=object)), ""]
    return md, out


if __name__ == "__main__":
    main()

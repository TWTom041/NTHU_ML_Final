"""SAM3 Agent on the official splits (fixed random sample of 200 spatial expressions
per RefCOCO/+/g split, seed 0) and its single-stream latency.

Single-GPU mode (`scripts/agent_official.sh`): vLLM (agent_server/serve.sh, reduced
--gpu-memory-utilization) and SAM3 share one V100 inside one gpu_slot job. Official
`sam3.agent.agent_core` loop, unchanged, via `spatial_sam3.agent_runner` (fp16, max_tokens
4096, prefix caching), as in the dev runs. Two MLLMs (`--agent`, see AGENTS): `sam3-agent`
(Qwen3-VL-8B-Thinking, the main baseline) and `sam3-agent-27b` (Qwen3.8-27B, 4-bit GPTQ);
each has its own run directories and output files.

  eval      the sample `data/agent_sample.csv` (created once, then committed), interleaved
            across splits so partial runs stay balanced; `--concurrency` sessions share vLLM.
            Resumable: one record.json per (dataset, sent_id) under
            $ML_ROOT/agent_runs/<run>/<dataset>/<sent_id>/. Agent errors (malformed MLLM
            output) count as an empty prediction (IoU 0), as the official loop raises.
  latency   `data/latency_sample.csv` (the sample every method is timed on), one session at a
            time after WARMUP untimed sessions; record.json per expression under
            $ML_ROOT/agent_runs/<latency run>/. Writes results/official/latency_<agent>.json in the
            format of evaluation.latency (stages: mllm = generation calls, sam3 = SAM3 tool
            calls, other = agent loop, overlays, JSON).
  summarize results/official/<agent sample out>.{json,md} from the eval records (partial runs too).

    scripts/agent_official.sh eval --concurrency 4
    scripts/agent_official.sh latency
    AGENT=sam3-agent-27b scripts/agent_official.sh eval --concurrency 4
    python -m spatial_sam3.evaluation.agent_official summarize
"""

import argparse
import json
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from spatial_sam3.data import refcoco
from spatial_sam3.evaluation.benchmarks import REFCOCO_BENCHMARKS
from spatial_sam3.evaluation.latency import SAMPLE_PATH as LATENCY_SAMPLE_PATH
from spatial_sam3.evaluation.latency import load_sample as load_latency_sample
from spatial_sam3.masks import MATCH_IOU
from spatial_sam3.paths import DERIVED_DIR, ML_ROOT, REPO_ROOT, RESULTS_DIR

SAMPLE_PATH = DERIVED_DIR / "agent_sample.csv"
SEED = 0
PER_SPLIT = 200
OUT_DIR = RESULTS_DIR / "official"


@dataclass(frozen=True)
class AgentSpec:
    model: str  # name served by agent_server (scripts/agent_official.sh sets the matching serve options)
    label: str
    run: str  # $ML_ROOT/agent_runs/<run> (eval records)
    latency_run: str  # $ML_ROOT/agent_runs/<latency_run>
    sample_out: str  # results/official/<sample_out>.{json,md}


AGENTS = {
    "sam3-agent": AgentSpec("Qwen/Qwen3-VL-8B-Thinking", "Qwen3-VL-8B-Thinking, vLLM 0.19.1 fp16",
                            "official", "latency", "agent_sample"),
    "sam3-agent-27b": AgentSpec("palmfuture/Qwen3.8-27B-GPTQ-Int4",
                                "Qwen3.8-27B, 4-bit GPTQ community quant (palmfuture, rev d85a556), vLLM 0.19.1 fp16 activations",
                                "official-27b", "latency-27b", "agent_sample_27b"),
}
WARMUP = 2
SUBSETS = ("spatial", "absolute", "ordinal", "relative")
SAMPLE_COLUMNS = ["benchmark", "dataset", "split", "sent_id", "image_id", "relation", "sentence"]


def load_sample() -> pd.DataFrame:
    """200 spatial expressions per RefCOCO/+/g split (seed 0); built once, then read back."""
    if not SAMPLE_PATH.exists():
        parts = []
        for b in REFCOCO_BENCHMARKS:
            df = b.expressions().sample(n=PER_SPLIT, random_state=SEED)
            parts.append(df.assign(benchmark=b.name)[SAMPLE_COLUMNS])
        pd.concat(parts).to_csv(SAMPLE_PATH, index=False)
    return pd.read_csv(SAMPLE_PATH)


def _with_annotations(sample: pd.DataFrame) -> pd.DataFrame:
    ann = refcoco.load_expressions()[["dataset", "sent_id", "split", "file_name", "height", "width", "segmentation"]]
    out = sample.merge(ann, on=["dataset", "sent_id", "split"], how="left", validate="one_to_one")
    if out["segmentation"].isna().any():
        raise ValueError("sample rows without annotations")
    return out


def _interleave(sample: pd.DataFrame) -> pd.DataFrame:
    """Round-robin over benchmarks (keeping each benchmark's sample order)."""
    rank = sample.groupby("benchmark").cumcount()
    return sample.assign(_rank=rank).sort_values(["_rank", "benchmark"], kind="stable").drop(columns="_rank")


def _agent(server_url: str, spec: AgentSpec):
    import torch

    from spatial_sam3.agent_runner import AgentRunner
    from spatial_sam3.sam3_runner import Sam3Runner

    return AgentRunner(Sam3Runner(amp_dtype=torch.float16), server_url, spec.model)


def _session(agent, r, run_dir: Path) -> dict:
    """One agent session on row `r` (with annotations); record.json makes it resumable."""
    work_dir = run_dir / r.dataset / str(int(r.sent_id))
    record_path = work_dir / "record.json"
    if record_path.exists():
        return json.loads(record_path.read_text())
    out = agent.run(str(refcoco.image_path(r.file_name)), r.sentence, work_dir)
    gt = refcoco.decode_mask(r.segmentation, int(r.height), int(r.width))
    pred = np.logical_or.reduce(out["masks"]) if out["masks"] else np.zeros_like(gt)
    inter, union = int((pred & gt).sum()), int((pred | gt).sum())
    record = {
        "benchmark": getattr(r, "benchmark", None),
        "dataset": r.dataset,
        "split": r.split,
        "sent_id": int(r.sent_id),
        "relation": r.relation,
        "sentence": r.sentence,
        "status": out["status"],
        "num_masks": len(out["masks"]),
        "iou": inter / union if union else 0.0,
        "inter": inter,
        "union": union,
        **{k: out[k] for k in ("num_mllm_calls", "mllm_seconds", "num_sam3_calls", "sam3_seconds", "seconds")},
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    record_path.write_text(json.dumps(record))
    print(json.dumps({k: record[k] for k in ("benchmark", "sent_id", "status", "iou", "num_mllm_calls", "seconds")}), flush=True)
    return record


def load_records(run_dir: Path, sample: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for r in sample.itertuples(index=False):
        p = run_dir / r.dataset / str(int(r.sent_id)) / "record.json"
        if p.exists():
            recs.append(json.loads(p.read_text()))
    return pd.DataFrame(recs)


def run_eval(args) -> None:
    spec, run_dir = AGENTS[args.agent], ML_ROOT / "agent_runs" / AGENTS[args.agent].run
    sample = _interleave(_with_annotations(load_sample()))
    done = load_records(run_dir, sample)
    print(f"{args.agent}: {len(done)} / {len(sample)} agent sessions done", flush=True)
    agent = _agent(args.server_url, spec)
    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(lambda r: _session(agent, r, run_dir), sample.itertuples(index=False)))
    summarize(args.agent)


def _metrics(g: pd.DataFrame) -> dict:
    return {
        "n": len(g),
        "gIoU": float(g["iou"].mean()) if len(g) else float("nan"),
        "cIoU": float(g["inter"].sum() / max(g["union"].sum(), 1)) if len(g) else float("nan"),
        "Acc@0.5": float((g["iou"] >= MATCH_IOU).mean()) if len(g) else float("nan"),
        "error rate": float((g["status"] != "ok").mean()) if len(g) else float("nan"),
        "MLLM calls": float(g["num_mllm_calls"].mean()) if len(g) else float("nan"),
        "median s (concurrent)": float(g["seconds"].median()) if len(g) else float("nan"),
    }


def summarize(name: str = "sam3-agent") -> dict:
    from spatial_sam3.evaluation.summary import render_table

    spec = AGENTS[name]
    sample = load_sample()
    df = load_records(ML_ROOT / "agent_runs" / spec.run, sample)
    rows = []
    for b in REFCOCO_BENCHMARKS:
        g = df[df["benchmark"] == b.name] if len(df) else df
        for s in SUBSETS:
            gs = g if s == "spatial" or not len(g) else g[g["relation"] == s]
            rows.append({"benchmark": b.name, "subset": s, "sample n": int((sample["benchmark"] == b.name).sum()
                                                                            if s == "spatial" else
                                                                            ((sample["benchmark"] == b.name) & (sample["relation"] == s)).sum()),
                         **_metrics(gs)})
    rows.append({"benchmark": "pooled", "subset": "spatial", "sample n": len(sample), **_metrics(df)})
    errors = df.loc[df["status"] != "ok", "status"].str.split(":").str[:2].str.join(":").value_counts().to_dict() if len(df) else {}
    out = {
        "method": name,
        "sample": str(SAMPLE_PATH.relative_to(REPO_ROOT)),
        "sample_seed": SEED,
        "sample_join_key": ["dataset", "sent_id"],
        "done": len(df),
        "total": len(sample),
        "config": {"mllm": f"{spec.label}, prefix caching, max_tokens 4096",
                   "layout": "single GPU: vLLM + SAM3 (fp16) on one V100", "loop": "sam3.agent.agent_core, unchanged",
                   "errors": "agent errors count as IoU 0"},
        "summary": rows,
        "errors": errors,
        "records": df.round(5).to_dict(orient="list") if len(df) else {},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{spec.sample_out}.json").write_text(json.dumps(out))
    (OUT_DIR / f"{spec.sample_out}.md").write_text(
        f"# SAM3 Agent ({spec.label}) on the official-split sample ({len(df)} / {len(sample)} sessions done)\n\n"
        f"Sample `{out['sample']}`: {PER_SPLIT} spatial expressions per RefCOCO/+/g split, seed {SEED}. "
        "Official agent loop, MLLM (vLLM) and SAM3 (fp16) on one V100; agent errors count as IoU 0. "
        "`median s (concurrent)` is per session with several sessions sharing the GPU; single-stream latency "
        f"is in `latency_{name}.json`.\n\n"
        + render_table(pd.DataFrame(rows))
        + "\nErrors: " + (", ".join(f"{k} × {v}" for k, v in errors.items()) or "none") + "\n"
    )
    return out


def _stats(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90)),
            "min": float(v.min()), "max": float(v.max())}


def run_latency(args) -> None:
    import torch

    from spatial_sam3.evaluation import summary

    spec, latency_dir = AGENTS[args.agent], ML_ROOT / "agent_runs" / AGENTS[args.agent].latency_run
    sample = load_latency_sample()
    ann = refcoco.load_expressions()[["dataset", "sent_id", "split", "segmentation"]]
    sample = sample.merge(ann, on=["dataset", "sent_id", "split"], how="left", validate="one_to_one")
    agent = _agent(args.server_url, spec)
    todo = [r for r in sample.itertuples(index=False)
            if not (latency_dir / r.dataset / str(int(r.sent_id)) / "record.json").exists()]
    print(f"{len(sample) - len(todo)} / {len(sample)} latency sessions done", flush=True)
    if todo:
        for k, r in enumerate(sample.head(WARMUP).itertuples(index=False)):  # untimed, outside the record dirs
            agent.run(str(refcoco.image_path(r.file_name)), r.sentence, latency_dir / "_warmup" / str(k))
        for r in todo:
            _session(agent, r, latency_dir)
    df = load_records(latency_dir, sample)
    df["other"] = df["seconds"] - df["mllm_seconds"] - df["sam3_seconds"]
    result = {
        "method": args.agent,
        "description": f"SAM3 Agent (official agent_core loop, {spec.label} + SAM3 fp16, one V100)",
        "sample": str(LATENCY_SAMPLE_PATH.relative_to(REPO_ROOT)),
        "sample_seed": 0,
        "sample_join_key": ["dataset", "sent_id"],
        "n": len(df),
        "warmup": WARMUP,
        "protocol": "single stream (one session at a time), agent_inference wall-clock from image path to final masks; "
        "vLLM server and SAM3 loaded and warm; untimed warmup sessions",
        "gpu": torch.cuda.get_device_name(),
        "precision": "fp16 (vLLM dtype float16; SAM3 autocast)",
        "host": platform.node(),
        "slurm_jobs": sorted({str(j) for j in df["slurm_job"].dropna()}),
        "total": _stats(df["seconds"]),
        "stages": {"mllm": _stats(df["mllm_seconds"]), "sam3": _stats(df["sam3_seconds"]), "other": _stats(df["other"])},
        "mllm_calls": _stats(df["num_mllm_calls"]),
        "error_rate": float((df["status"] != "ok").mean()),
        "gIoU_on_sample": float(df["iou"].mean()),
        "by_relation": {rel: {"n": len(g), **_stats(g["seconds"])} for rel, g in df.groupby("relation")},
        "records": df.drop(columns=["sentence"]).round(4).to_dict(orient="records"),
    }
    (OUT_DIR / f"latency_{args.agent}.json").write_text(json.dumps(result, indent=1))
    summary.write_all()
    print(json.dumps({k: result[k] for k in ("n", "total", "stages", "mllm_calls", "error_rate")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("eval", "latency", "summarize", "sample"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--server-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--agent", choices=list(AGENTS), default="sam3-agent")
    args = ap.parse_args()
    if args.mode == "sample":
        s = load_sample()
        print(s.groupby(["benchmark", "relation"]).size().unstack(fill_value=0))
    elif args.mode == "eval":
        run_eval(args)
    elif args.mode == "latency":
        run_latency(args)
    else:
        out = summarize(args.agent)
        print((OUT_DIR / f"{AGENTS[args.agent].sample_out}.md").read_text(), out["done"])


if __name__ == "__main__":
    main()

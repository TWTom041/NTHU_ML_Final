"""SAM3 Agent on a stratified sample of dev spatial expressions (gate G2 teacher precision,
Agent gIoU vs plain SAM3 on the same expressions, latency and MLLM call counts).

Needs a running agent_server; use scripts/agent_job.sh, which starts it on one GPU and runs
this module on the other:

    scripts/agent_job.sh --per-cell 4 --concurrency 4 --tag pilot
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

from spatial_sam3.agent_runner import DEFAULT_MODEL, AgentRunner, decode_final_masks
from spatial_sam3.data import refcoco, splits
from spatial_sam3.masks import iou
from spatial_sam3.paths import ML_ROOT, RESULTS_DIR
from spatial_sam3.sam3_runner import Sam3Runner

SEED = 0
MATCH_IOU = 0.5


def stratified_sample(per_cell: int) -> pd.DataFrame:
    df = refcoco.load_expressions()
    dev = df[(df["split"] == "train") & df["image_id"].isin(splits.read_split("dev")) & df["relation"].notna()]
    return (
        dev.sample(frac=1.0, random_state=SEED)
        .groupby(["dataset", "relation"])
        .head(per_cell)
        .reset_index(drop=True)
    )


def load_baseline() -> dict[tuple[str, int], dict]:
    """Plain-SAM3 dev records keyed by (dataset, sent_id): sent_ids repeat across datasets."""
    return {(r["dataset"], r["sent_id"]): r for r in json.loads((RESULTS_DIR / "baseline_dev.json").read_text())}


def summarize(records: list[dict], concurrency: int) -> dict:
    df = pd.DataFrame(records)
    ok = df[df["status"] == "ok"]
    return {
        "n": len(df),
        "ok_rate": float((df["status"] == "ok").mean()),
        "agent_gIoU": float(df["iou"].mean()),
        "sam3_gIoU_same_expressions": float(df["sam3_iou"].mean()),
        "agent_acc@0.5 (teacher precision)": float((df["iou"] >= MATCH_IOU).mean()),
        "sam3_acc@0.5_same_expressions": float((df["sam3_iou"] >= MATCH_IOU).mean()),
        "mean_mllm_calls": float(ok["num_mllm_calls"].mean()) if len(ok) else None,
        "median_seconds_concurrent": float(df["seconds"].median()),
        "concurrency": concurrency,
        "by_relation": {
            rel: {"n": len(g), "agent_gIoU": float(g["iou"].mean()), "sam3_gIoU": float(g["sam3_iou"].mean())}
            for rel, g in df.groupby("relation")
        },
        "errors": df.loc[df["status"] != "ok", "status"].value_counts().to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-cell", type=int, help="expressions per dataset x relation cell")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--server-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model name served by agent_server (MODEL=...)")
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--resummarize", action="store_true", help="recompute sam3_iou and the summary of saved records only"
    )
    args = parser.parse_args()
    out_path = RESULTS_DIR / f"agent_dev_{args.tag}.json"
    baseline = load_baseline()

    if args.resummarize:
        saved = json.loads(out_path.read_text())
        records = saved["records"]
        for rec in records:
            rec["sam3_iou"] = baseline[(rec["dataset"], rec["sent_id"])]["iou_top"]
        summary = summarize(records, saved["summary"]["concurrency"])
        out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
        print(json.dumps(summary, indent=2))
        return

    sample = stratified_sample(args.per_cell)
    agent = AgentRunner(Sam3Runner(amp_dtype=torch.float16), args.server_url, args.model)
    run_dir = ML_ROOT / "agent_runs" / args.tag

    def evaluate(r) -> dict:
        work_dir = run_dir / r.dataset / str(r.sent_id)
        record_path = work_dir / "record.json"
        if record_path.exists():  # resumed run
            return json.loads(record_path.read_text())
        gt = refcoco.decode_mask(r.segmentation, r.height, r.width)
        if (work_dir / "final.json").exists():
            # Finished by a run that predates record.json: masks are on disk, timings are not.
            out = {"status": "ok", "masks": decode_final_masks(json.loads((work_dir / "final.json").read_text())),
                   "num_mllm_calls": None, "mllm_seconds": None, "seconds": None}
        else:
            out = agent.run(str(refcoco.image_path(r.file_name)), r.sentence, work_dir)
        pred = np.logical_or.reduce(out["masks"]) if out["masks"] else np.zeros_like(gt)
        record = {
            "sent_id": int(r.sent_id),
            "dataset": r.dataset,
            "relation": r.relation,
            "sentence": r.sentence,
            "status": out["status"],
            "num_masks": len(out["masks"]),
            "iou": iou(pred, gt),
            "sam3_iou": baseline[(r.dataset, int(r.sent_id))]["iou_top"],
            "num_mllm_calls": out["num_mllm_calls"],
            "mllm_seconds": out["mllm_seconds"],
            "seconds": out["seconds"],
        }
        work_dir.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record))
        print(json.dumps(record), flush=True)
        return record

    with ThreadPoolExecutor(args.concurrency) as pool:
        records = list(pool.map(evaluate, sample.itertuples(index=False)))
    summary = summarize(records, args.concurrency)
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

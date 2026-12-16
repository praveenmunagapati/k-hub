"""Stage 4: evaluate the ONNX TastePepAI platform (SpepToxPred + LA-VAE) on held-out test data."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baseline import compute_binary_metrics
from src.features import nw_similarity, parse_taste_patterns, partition_taste_peptides
from src.predictor import Predictor


def main():
    params = yaml.safe_load(open("params.yaml"))
    ep = params["eval"]
    tp = params["train"]

    p = Predictor("models")

    # 1. Evaluate SpepToxPred ONNX ensemble on held-out tox_test.csv
    tox_test = pd.read_csv("data/prepared/tox_test.csv")
    test_seqs = tox_test["sequence"].astype(str).tolist()
    y_test = tox_test["label"].to_numpy(dtype=int)

    t0 = time.time()
    ens_probs, per_model = p.predict_toxicity_batch(test_seqs, validate=False)
    ms_per_peptide = (time.time() - t0) * 1000.0 / max(1, len(test_seqs))
    tox_m = compute_binary_metrics(y_test, ens_probs, threshold=p.tox_threshold)

    report_lines = [
        "SpepToxPred Independent Test Evaluation (ONNX Runtime)",
        f"Test set size: {len(test_seqs)} (toxic={int(y_test.sum())}, non-toxic={int((y_test == 0).sum())})",
        f"Ensemble: Acc={tox_m['accuracy']:.4f}, Prec={tox_m['precision']:.4f}, "
        f"Recall={tox_m['recall']:.4f}, Spec={tox_m['specificity']:.4f}, "
        f"F1={tox_m['f1']:.4f}, MCC={tox_m['mcc']:.4f}, AUROC={tox_m['auroc']:.4f}",
        "",
        "Per-base-model ONNX breakdown:",
    ]
    per_model_metrics = {}
    for name, probs in per_model.items():
        cm = compute_binary_metrics(y_test, probs, threshold=p.tox_threshold)
        per_model_metrics[name] = cm
        report_lines.append(
            f"  {name:<5} (w={p.tox_weights[name]:.1f}): "
            f"MCC={cm['mcc']:.4f}, Acc={cm['accuracy']:.4f}, F1={cm['f1']:.4f}, AUROC={cm['auroc']:.4f}"
        )

    # 2. Evaluate LA-VAE generation (Case study: sweet+salty+umami avoiding bitter)
    case_pattern = str(tp.get("case_study_pattern", "x10xx,xx01x,xx0x1"))
    taste_df = pd.read_csv("data/prepared/taste_peptides.csv")
    records = list(zip(taste_df["taste_code"].astype(str), taste_df["sequence"].astype(str)))
    pos_ref, _ = partition_taste_peptides(records, parse_taste_patterns(case_pattern))
    pos_ref_subset = pos_ref[:200]

    design_res = p.design_peptides(
        pattern=case_pattern,
        n_samples=int(ep.get("n_generate", 1000)),
        top_fraction=float(ep.get("top_fraction", 0.25)),
        cluster_threshold=float(ep.get("cluster_threshold", 70.0)),
        max_candidates=int(ep.get("max_candidates", 50)),
        only_non_toxic=False,
        seed=int(tp.get("seed", 42)),
    )
    candidates = design_res["candidates"]

    n_sampled = max(1, design_res["n_sampled"])
    vae_validity = float(design_res["n_valid"] / n_sampled)
    unique_count = len({c["sequence"] for c in candidates})
    n_cands = max(1, len(candidates))
    vae_nontoxic_rate = (
        float(sum(1 for c in candidates if c["toxicity_status"] == "Non-toxic") / len(candidates))
        if candidates
        else 0.0
    )
    vae_mean_conf = (
        float(np.mean([c["vae_confidence"] for c in candidates])) if candidates else 0.0
    )
    vae_contrastive_margin = (
        float(np.mean([c.get("avg_dist_to_negative", 0.0) - c["avg_dist_to_positive"] for c in candidates]))
        if candidates
        else 0.0
    )
    # Novelty: fraction of candidates with < 50% NW identity to all positive training peptides (Fig F-B)
    novel_count = 0
    for c in candidates:
        max_sim = max((nw_similarity(c["sequence"], ref) for ref in pos_ref_subset), default=0.0)
        c["max_train_nw_similarity"] = round(float(max_sim), 2)
        if max_sim < 50.0:
            novel_count += 1
    vae_novelty_lt50 = float(novel_count / len(candidates)) if candidates else 0.0

    # Score official TasToxPred all_test.fasta candidates as sanity benchmark
    cand_df = pd.read_csv("data/prepared/all_test.csv")
    cand_probs, _ = p.predict_toxicity_batch(cand_df["sequence"].astype(str).tolist(), validate=False)
    all_test_nontoxic_rate = float((cand_probs < p.tox_threshold).mean()) if len(cand_probs) else 0.0

    report_lines.extend(
        [
            "",
            f"LA-VAE Generation Evaluation ({case_pattern}):",
            f"  Sampled={design_res['n_sampled']}, Valid={design_res['n_valid']} ({vae_validity:.3f}), "
            f"Screened={design_res['n_screened']}, Clusters={design_res['n_clusters']}, Top={len(candidates)}",
            f"  Unique={unique_count}/{n_cands}, Novelty (<50% NW)={vae_novelty_lt50:.3f}, "
            f"Non-toxic pass rate={vae_nontoxic_rate:.3f}, Mean confidence={vae_mean_conf:.4f}, "
            f"Contrastive margin={vae_contrastive_margin:.4f}",
            f"  Paper all_test.fasta (n={len(cand_df)}) non-toxic rate={all_test_nontoxic_rate:.3f}",
        ]
    )

    metrics = {
        "tox_accuracy": tox_m["accuracy"],
        "tox_precision": tox_m["precision"],
        "tox_recall": tox_m["recall"],
        "tox_specificity": tox_m["specificity"],
        "tox_f1": tox_m["f1"],
        "tox_mcc": tox_m["mcc"],
        "tox_auroc": tox_m["auroc"],
        "ms_per_peptide": float(ms_per_peptide),
        "n_tox_test": int(len(test_seqs)),
        "vae_validity": vae_validity,
        "vae_novelty_lt50": vae_novelty_lt50,
        "vae_nontoxic_rate": vae_nontoxic_rate,
        "vae_mean_confidence": vae_mean_conf,
        "vae_contrastive_margin": vae_contrastive_margin,
        "vae_n_clusters": int(design_res["n_clusters"]),
        "all_test_nontoxic_rate": all_test_nontoxic_rate,
    }

    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/eval.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    full_report = "\n".join(report_lines)
    Path("metrics/eval_report.txt").write_text(full_report, encoding="utf-8")

    cand_rows = [
        {
            "sequence": c["sequence"],
            "length": c["length"],
            "vae_confidence": c["vae_confidence"],
            "avg_dist_to_positive": c["avg_dist_to_positive"],
            "avg_dist_to_negative": c.get("avg_dist_to_negative"),
            "diff_avg_dist_pos_neg": c.get("diff_avg_dist_pos_neg"),
            "toxicity_probability": c["toxicity_probability"],
            "toxicity_status": c["toxicity_status"],
            "is_novel": c["is_novel"],
            "max_train_nw_similarity": c["max_train_nw_similarity"],
            **c["physicochemical"],
        }
        for c in candidates
    ]
    pd.DataFrame(cand_rows).to_csv("metrics/generated_candidates.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(full_report)


if __name__ == "__main__":
    main()

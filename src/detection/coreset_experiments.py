"""Phase 3-5 Coreset Replay experiments on chronological BGL."""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from src.detection.adaptation import AdaptationBudget
from src.detection.continual_adaptation import run_bgl_continual_method

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "experiments" / "coreset_replay"


def main() -> None:
    with open(CACHE_DIR / "bgl_sessions.pkl", "rb") as f:
        ds = pickle.load(f)

    n = len(ds.session_ids)
    fe, ce, pe = int(0.4 * n), int(0.5 * n), int(0.6 * n)
    fit_seqs = [ds.template_sequences[i] for i in range(0, fe) if ds.labels[i] == 0]
    cal_seqs = [ds.template_sequences[i] for i in range(fe, ce) if ds.labels[i] == 0]
    prot_seqs = [ds.template_sequences[i] for i in range(ce, pe) if ds.labels[i] == 0]
    stream_seqs = ds.template_sequences[pe:]
    stream_labels = ds.labels[pe:]

    budgets = (500, 1000, 2000, 5500)
    strategies = (
        "tail_slicing",
        "random_reservoir",
        "template_stratified",
        "gmm_stratified",
        "combined_coreset",
    )
    seeds = (42, 7, 13)

    print("[Coreset] Running Phase 3-4: 4 budgets x 5 strategies x 3 seeds...")
    sweep_rows: List[Dict[str, object]] = []
    for b_size in budgets:
        for strat in strategies:
            seed_runs = []
            for s in seeds:
                ad_b = AdaptationBudget(
                    max_updates=2,
                    max_verified_samples_per_update=100,
                    min_windows_between_updates=3,
                    max_historical_samples=b_size,
                )
                r = run_bgl_continual_method(
                    "D_proposed",
                    fit_seqs,
                    cal_seqs,
                    prot_seqs,
                    stream_seqs,
                    stream_labels,
                    seed=s,
                    budget=ad_b,
                    replay_strategy=strat,
                )
                r.pop("_preds")
                seed_runs.append({"seed": s, **r})

            ov_f1 = [x["overall"]["f1"] for x in seed_runs]
            ov_pr = [x["overall"]["pr_auc"] for x in seed_runs]
            p2_f1 = [x["second_half_post_drift"]["f1"] for x in seed_runs]
            p_fpr = [x["adaptation"]["protected_fpr_final"] for x in seed_runs]
            f_del = [x["adaptation"]["forgetting_delta"] for x in seed_runs]
            tpl_c = [x["replay_coverage"]["template_coverage"] if x["replay_coverage"] else 1.0 for x in seed_runs]
            rare_c = [x["replay_coverage"]["rare_template_coverage"] if x["replay_coverage"] else 1.0 for x in seed_runs]
            gmm_c = [x["replay_coverage"]["gmm_component_coverage"] if x["replay_coverage"] else 1.0 for x in seed_runs]

            row = {
                "budget": b_size,
                "strategy": strat,
                "f1_mean": float(np.mean(ov_f1)),
                "f1_std": float(np.std(ov_f1)),
                "pr_auc_mean": float(np.mean(ov_pr)),
                "pr_auc_std": float(np.std(ov_pr)),
                "post_drift_f1_mean": float(np.mean(p2_f1)),
                "protected_fpr_mean": float(np.mean(p_fpr)),
                "forgetting_delta_mean": float(np.mean(f_del)),
                "template_coverage_mean": float(np.mean(tpl_c)),
                "rare_template_coverage_mean": float(np.mean(rare_c)),
                "gmm_coverage_mean": float(np.mean(gmm_c)),
                "replay_select_s_mean": float(np.mean([x["efficiency"]["total_replay_select_s"] for x in seed_runs])),
                "adapt_s_mean": float(np.mean([x["efficiency"]["total_adapt_s"] for x in seed_runs])),
                "peak_mb_mean": float(np.mean([x["efficiency"]["peak_adapt_mb"] for x in seed_runs])),
                "per_seed": seed_runs,
            }
            sweep_rows.append(row)
            print(
                f"  B={b_size:4d} | {strat:20s} | F1={row['f1_mean']:.4f}+/-{row['f1_std']:.4f} | "
                f"PR={row['pr_auc_mean']:.4f} | PostF1={row['post_drift_f1_mean']:.4f} | "
                f"TplCov={row['template_coverage_mean']:.3f} | RareCov={row['rare_template_coverage_mean']:.3f} | "
                f"GMMCov={row['gmm_coverage_mean']:.2f}"
            )

    print("\n[Coreset] Running Phase 5: 5-way ablation at B=1000 (Seed 42)...")
    ablation_strategies = (
        "template_stratified",
        "gmm_stratified",
        "temporal_stratified",
        "combined_coreset",
        "combined_no_rare",
    )
    ablation_rows = []
    for strat in ablation_strategies:
        ad_b = AdaptationBudget(
            max_updates=2,
            max_verified_samples_per_update=100,
            min_windows_between_updates=3,
            max_historical_samples=1000,
        )
        r = run_bgl_continual_method(
            "D_proposed",
            fit_seqs,
            cal_seqs,
            prot_seqs,
            stream_seqs,
            stream_labels,
            seed=42,
            budget=ad_b,
            replay_strategy=strat,
        )
        r.pop("_preds")
        ablation_rows.append({"strategy": strat, **r})
        cov = r["replay_coverage"] or {}
        print(
            f"  {strat:22s}: F1={r['overall']['f1']:.4f}, PR={r['overall']['pr_auc']:.4f}, "
            f"PostF1={r['second_half_post_drift']['f1']:.4f}, FPR={r['overall']['fpr']:.4f}, "
            f"RareCov={cov.get('rare_template_coverage', 0):.3f}, TplCov={cov.get('template_coverage', 0):.3f}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "coreset_results.json", "w", encoding="utf-8") as f:
        json.dump({"budget_sweep": sweep_rows, "ablation_b1000": ablation_rows}, f, indent=2)
    print(f"[Coreset] Saved to {OUT_DIR / 'coreset_results.json'}")


if __name__ == "__main__":
    main()

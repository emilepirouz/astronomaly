"""Simulated active learning: the catalogue's scores stand in for the expert."""

import argparse
import os

import numpy as np
import pandas as pd

from astronomaly.anomaly_detection import protege
from astronomaly.utils.utils import (
    furthest_point_initial_selection,
    pca_based_initial_selection,
)


def random_selection(features, n, seed):
    scores = pd.DataFrame(0, index=features.index, columns=["score"])
    scores.iloc[np.random.default_rng(seed).choice(len(features), n, replace=False)] = 5
    return scores.sort_values("score", ascending=False)


INITS = {
    "pc1": lambda features, n, seed: pca_based_initial_selection(features, n),
    "furthest_point": furthest_point_initial_selection,
    "random": random_selection,
}
SCORERS = {"gp": protege.GaussianProcess, "rf": protege.RandomForest}


def run_al(features, labels, scores, scorer, output_dir, n_labels):
    """The scores frame after every batch of 10 labels, keyed by label count."""
    scores = scores.copy()
    scores["human_label"] = -1
    scores = scores.sort_values("score", ascending=False)
    model = scorer(features, force_rerun=True, output_dir=output_dir, ei_tradeoff=3)
    snapshots = {}
    batch = scores.index[:10]  # cold start
    for n in range(10, n_labels + 1, 10):
        scores.loc[batch, "human_label"] = labels.loc[batch, "human_label"]
        out = model.run(model.combine_data_frames(features, scores))
        scores["trained_score"] = out["trained_score"]
        scores["acquisition"] = out["acquisition"]
        snapshots[n] = scores.copy()
        unlabelled = scores[scores.human_label == -1]
        batch = unlabelled.sort_values("acquisition", ascending=False).index[:10]
    return snapshots


def recall_at_100(scores, labels):
    y = labels["human_label"].to_numpy()
    top = np.argsort(-scores.reindex(labels.index).to_numpy(dtype=float))[:100]
    return float((y[top] >= 4).sum() / (y >= 4).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", choices=INITS, default="furthest_point")
    ap.add_argument("--scorer", choices=SCORERS, default="gp")
    ap.add_argument("--features", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-labels", type=int, default=300)
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(args.features), args.name)
    os.makedirs(out_dir, exist_ok=True)

    catalogue = pd.read_csv("data/protege_catalogue.csv").set_index("objid")
    scores = catalogue["evaluation_subset_author_ML_score"]
    labels = scores[scores != -1].astype(int).to_frame("human_label")
    features = pd.read_parquet(args.features).loc[labels.index]

    recall, rankings = {}, {}
    for seed in range(args.seeds):
        init = INITS[args.init](features, 10, seed)
        snapshots = run_al(
            features, labels, init, SCORERS[args.scorer], out_dir, args.n_labels
        )
        recall[seed] = {
            n: recall_at_100(s["trained_score"], labels) for n, s in snapshots.items()
        }
        rankings[f"seed{seed}"] = snapshots[args.n_labels]["trained_score"]
        print(f"seed {seed} done", flush=True)

    recall = pd.DataFrame(recall).T  # seeds x budgets
    out = os.path.join(out_dir, args.name)
    metrics = pd.DataFrame(
        {"recall@100_mean": recall.mean(), "recall@100_std": recall.std().fillna(0.0)}
    )
    metrics.rename_axis("budget").to_csv(f"{out}_metrics.csv")
    per_seed = recall.stack().rename_axis(["seed", "budget"]).rename("recall@100")
    per_seed.reset_index().to_csv(f"{out}_per_seed.csv", index=False)
    pd.DataFrame(rankings).rename_axis("objid").to_csv(f"{out}_rankings.csv")
    print(metrics.round(3).to_string())


if __name__ == "__main__":
    main()

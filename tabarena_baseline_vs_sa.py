from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split

# Defaults to a CSV sitting next to this script; pass --metadata-path to override.
DEFAULT_METADATA_PATH = Path(__file__).resolve().parent / "curated_tabarena_dataset_metadata.csv"


def compute_metric_error(
    problem_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray | None = None,
) -> tuple[float, float | None]:
    if problem_type == "binary":
        metric_error = 1.0 - roc_auc_score(y_true, y_pred[:, 1])
    elif problem_type == "multiclass":
        metric_error = log_loss(y_true, y_pred)
    else:
        residuals = y_pred - y_true
        metric_error = float(np.sqrt(np.mean(residuals ** 2)))

    if classes is not None:
        y_pred_labels = classes[np.argmax(y_pred, axis=1)]
        accuracy = float(np.mean(y_pred_labels == y_true))
    else:
        accuracy = None

    return metric_error, accuracy


def fetch_openml_dataset(did, name):
    """Download and parse a dataset once; splitting is done separately per seed."""
    import openml

    print(f"  [data] {name} (did={did}) ...", end=" ", flush=True)
    for attempt in range(2):
        try:
            ds = openml.datasets.get_dataset(
                did,
                download_data=True,
                download_qualities=False,
                download_features_meta_data=False,
            )
            break
        except Exception as e:
            if attempt == 1:
                raise
            print(f"\n  [retry] {e}", flush=True)
            time.sleep(20)
    X_df, y_df, _, _ = ds.get_data(
        dataset_format="dataframe",
        target=ds.default_target_attribute,
    )
    print(f"n={len(X_df)} | classes={len(np.unique(y_df.to_numpy().astype(str)))}")
    return X_df, y_df.to_numpy()


def split_dataset(X, y, seed):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    return X_tr, y_tr, X_te, y_te


def select_small_medium_large(meta_clf: pd.DataFrame) -> pd.DataFrame:
    """Pick 1 small + 1 medium + the largest classification dataset by num_instances."""
    by_size = meta_clf.sort_values("num_instances").reset_index(drop=True)
    idx = sorted({0, len(by_size) // 2, len(by_size) - 1})
    return by_size.iloc[idx]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run TabArena classification metrics for a baseline vs. selective-attention "
                    "TabICL checkpoint, head-to-head, on 1 small + 1 medium + the largest dataset."
    )
    parser.add_argument(
        "--baseline", required=True, type=Path,
        help="Path to the baseline (non-selective-attention) TabICL checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--sa", required=True, type=Path,
        help="Path to the selective-attention TabICL checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Where to write results. Defaults to './tabarena_baseline_vs_sa_results'.",
    )
    parser.add_argument(
        "--metadata-path", type=Path, default=DEFAULT_METADATA_PATH,
        help="Path to the TabArena curated dataset metadata CSV.",
    )
    parser.add_argument(
        "--datasets", type=str, nargs="+", default=None,
        help="Explicit dataset_name(s) to run instead of the auto-selected small/medium/large "
             "triple (must match 'dataset_name' in the metadata CSV).",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2],
        help="Random seeds used for the train/test split of each dataset.",
    )
    parser.add_argument(
        "--device", default="cuda",
        help="Inference device passed to TabICLClassifier.",
    )
    parser.add_argument(
        "--n-estimators", type=int, default=8,
        help="Number of ensemble members.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from tabicl import TabICLClassifier

    # ── Setup ─────────────────────────────────────────────────────────────────
    output_dir = args.output_dir or Path.cwd() / "tabarena_baseline_vs_sa_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = {"baseline": args.baseline, "sa": args.sa}

    # ── Load metadata & select datasets ──────────────────────────────────────
    meta = pd.read_csv(args.metadata_path)
    meta_clf = meta[(meta["is_classification"] == True)].copy()

    if args.datasets is not None:
        selected = meta_clf[meta_clf["dataset_name"].isin(args.datasets)]
        missing = set(args.datasets) - set(selected["dataset_name"])
        if missing:
            raise ValueError(f"Dataset(s) not found in metadata: {sorted(missing)}")
    else:
        selected = select_small_medium_large(meta_clf)

    print(f"Selected {len(selected)} dataset(s):")
    for _, row in selected.sort_values("num_instances").iterrows():
        print(f"  {row['dataset_name']:<40s} n={int(row['num_instances']):>7} | {row['problem_type']}")

    # ── Main loop: fetch each dataset once, evaluate both checkpoints on it ───
    all_records = []

    for _, row in selected.iterrows():
        dataset_name = row["dataset_name"]
        problem_type = row["problem_type"]
        n_samples = int(row["num_instances"])
        metric = "roc_auc" if problem_type == "binary" else "log_loss"
        did = int(row["dataset_id"])

        print(f"\n{'=' * 60}")
        print(f"Dataset: {dataset_name} | {problem_type} | n={n_samples}")

        try:
            X, y = fetch_openml_dataset(did, dataset_name)
        except Exception as e:
            print(f"  [skip] {dataset_name} (did={did}): {e}")
            continue

        for seed in args.seeds:
            try:
                X_train, y_train, X_test, y_test = split_dataset(X, y, seed)
            except Exception as e:
                print(f"  Seed {seed}: [skip split] {e}")
                continue

            # Same split reused for both checkpoints so the comparison is apples-to-apples.
            for variant, checkpoint in checkpoints.items():
                print(f"  Seed {seed} [{variant}]:", end=" ", flush=True)

                t0 = time.perf_counter()
                model = TabICLClassifier(
                    n_estimators=args.n_estimators,
                    feat_shuffle_method="latin",
                    class_shuffle_method="shift",
                    outlier_threshold=4.0,
                    softmax_temperature=0.9,
                    average_logits=True,
                    support_many_classes=True,
                    batch_size=1,
                    kv_cache=False,
                    allow_auto_download=False,
                    model_path=str(checkpoint),
                    device=args.device,
                    use_amp="auto",
                    use_fa3="auto",
                    random_state=42,
                    verbose=False,
                )
                model.fit(X_train, y_train)
                time_train_s = time.perf_counter() - t0

                t1 = time.perf_counter()
                y_pred = model.predict_proba(X_test)
                time_infer_s = time.perf_counter() - t1

                classes = getattr(model, "classes_", None)
                metric_error, accuracy = compute_metric_error(problem_type, y_test, y_pred, classes=classes)
                accuracy_error = (1.0 - accuracy) if accuracy is not None else None

                print(f"error={metric_error:.4f} | accuracy={accuracy:.4f} | accuracy_error={accuracy_error:.4f} | "
                      f"train={time_train_s:.1f}s | infer={time_infer_s:.3f}s")

                all_records.append({
                    "dataset": dataset_name,
                    "variant": variant,
                    "seed": seed,
                    "metric_error": metric_error,
                    "accuracy": accuracy,
                    "accuracy_error": accuracy_error,
                    "metric": metric,
                    "problem_type": problem_type,
                    "time_train_s": time_train_s,
                    "time_infer_s": time_infer_s,
                    "num_instances": n_samples,
                })

                del model, y_pred
                gc.collect()

                # Checkpoint after each (dataset, seed, variant) so progress isn't lost on crash
                pd.DataFrame(all_records).to_parquet(
                    output_dir / "df_results_checkpoint.parquet", index=False
                )

            del X_train, y_train, X_test, y_test

        del X, y
        gc.collect()

    # ── Final save ────────────────────────────────────────────────────────────
    df_results = pd.DataFrame(all_records)
    df_results.to_parquet(output_dir / "df_results.parquet", index=False)
    df_results.to_csv(output_dir / "df_results.csv", index=False)

    print(f"\n{'=' * 60}")
    print(f"Done. {len(df_results)} rows saved to {output_dir}/df_results.parquet")

    if df_results.empty:
        return

    per_dataset = df_results.groupby(["dataset", "variant", "problem_type"])[
        ["metric_error", "accuracy", "time_train_s", "time_infer_s"]
    ].mean()
    print("\nPer-dataset averages (over seeds), baseline vs sa:")
    print(per_dataset.to_string())

    # baseline vs sa, side by side, with sa/baseline ratios for the two timings
    pivot = df_results.groupby(["dataset", "variant"])[
        ["metric_error", "accuracy", "time_train_s", "time_infer_s"]
    ].mean().unstack("variant")
    pivot = pivot.reindex(columns=["baseline", "sa"], level=1)
    if {"baseline", "sa"}.issubset(df_results["variant"].unique()):
        pivot[("train_ratio_sa_over_base", "")] = pivot[("time_train_s", "sa")] / pivot[("time_train_s", "baseline")]
        pivot[("infer_ratio_sa_over_base", "")] = pivot[("time_infer_s", "sa")] / pivot[("time_infer_s", "baseline")]
    print("\nHead-to-head (sorted by dataset size):")
    size_order = df_results.drop_duplicates("dataset").sort_values("num_instances")["dataset"]
    print(pivot.reindex(size_order).to_string())


if __name__ == "__main__":
    main()

"""Validate a search-ranking baseline and score the test candidates."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostError, CatBoostRanker, Pool

from pack_submission import CANDIDATE_KEY, CUTOFF, rank_candidates

NUMERIC_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
CATEGORICAL_FEATURES = ["category", "location_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
INPUT_DTYPES = {
    **dict.fromkeys(CANDIDATE_KEY + CATEGORICAL_FEATURES, "string"),
    **dict.fromkeys(NUMERIC_FEATURES, "float32"),
    "pctr": "float64",
    "day": "int32",
    "target": "int8",
}
DISCOUNTS = 1 / np.log2(np.arange(2, CUTOFF + 2))
LOSS = f"YetiRank:mode=NDCG;top={CUTOFF};dcg_type=Base;dcg_denominator=LogPosition"


def read_candidates(path: Path, *, labeled: bool = False, include_text: bool = False) -> pd.DataFrame:
    columns = CANDIDATE_KEY + FEATURES
    types = INPUT_DTYPES
    if labeled:
        columns += ["day", "target"]
    if include_text:
        columns += ["query", "title"]
        types = {**types, "query": "string", "title": "string"}
    candidates = pd.read_csv(
        path,
        usecols=columns,
        dtype=types,
        keep_default_na=False,
        na_values={name: ["", "NaN", "nan"] for name in NUMERIC_FEATURES},
    )
    if labeled:
        candidates = candidates.sort_values("search_id", kind="stable", ignore_index=True)
    return candidates


def validation_split(data: pd.DataFrame, validation_days: int) -> tuple[pd.Series, int]:
    days = np.sort(data["day"].unique())
    if not 0 < validation_days < len(days):
        raise ValueError("The holdout must leave at least one earlier labeled day for training.")
    cutoff_day = int(days[-validation_days])
    last_search_day = data.groupby("search_id", sort=False)["day"].transform("max")
    in_holdout = last_search_day.ge(cutoff_day)
    if in_holdout.all():
        raise ValueError("The holdout leaves no complete search groups for training.")
    return in_holdout, cutoff_day


def dcg_at_10(ordered: pd.DataFrame) -> pd.Series:
    positions = ordered.groupby("search_id", sort=False).cumcount().to_numpy()
    top = positions < CUTOFF
    gains = ordered.loc[top, "target"].to_numpy() * DISCOUNTS[positions[top]]
    return pd.Series(gains, index=ordered.loc[top, "search_id"]).groupby(level=0, sort=False).sum()


def ideal_dcg_at_10(data: pd.DataFrame) -> pd.Series:
    ideal_order = data[["search_id", "target"]].sort_values("target", ascending=False)
    ideal = dcg_at_10(ideal_order)
    active_searches = ideal[ideal.gt(0)]
    if active_searches.empty:
        raise ValueError("Validation needs at least one search with a positive target.")
    return active_searches


def ndcg_at_10(data: pd.DataFrame, scores: np.ndarray, ideal: pd.Series) -> float:
    candidates = data[CANDIDATE_KEY + ["target"]].assign(score=scores)
    observed = dcg_at_10(rank_candidates(candidates))
    return float((observed.loc[ideal.index] / ideal).mean())


def pctr_scores(data: pd.DataFrame) -> np.ndarray:
    scores = data["pctr"].to_numpy()
    return np.where(np.isfinite(scores), scores, np.finfo(np.float64).min)


def fit_ranker(
    data: pd.DataFrame,
    iterations: int,
    *,
    feature_columns: list[str] | None = None,
    loss_function: str = LOSS,
    random_seed: int = 42,
) -> CatBoostRanker:
    thread_count = min(os.process_cpu_count() or 1, 8)
    pool = Pool(
        data[FEATURES if feature_columns is None else feature_columns],
        label=data["target"],
        group_id=data["search_id"],
        cat_features=CATEGORICAL_FEATURES,
        thread_count=thread_count,
    )
    model = CatBoostRanker(
        loss_function=loss_function,
        iterations=iterations,
        depth=6,
        learning_rate=0.1,
        random_seed=random_seed,
        thread_count=thread_count,
        allow_writing_files=False,
        verbose=10,
    )
    model.fit(pool)
    return model


def write_predictions(test: pd.DataFrame, scores: np.ndarray, path: Path) -> None:
    if not np.isfinite(scores).all():
        raise ValueError("Every prediction score must be finite.")
    submission = test[CANDIDATE_KEY].assign(score=scores)
    destination = path.open("x", encoding="utf-8", newline="")
    try:
        with destination:
            submission.to_csv(destination, index=False, float_format="%.17g")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run_baseline(args: argparse.Namespace) -> None:
    labeled = read_candidates(args.train, labeled=True)
    in_holdout, cutoff_day = validation_split(labeled, args.validation_days)
    holdout = labeled.loc[in_holdout]
    ideal = ideal_dcg_at_10(holdout)
    print(f"Holdout from day {cutoff_day} with {len(ideal):,} searches with actions", flush=True)

    pctr_ndcg = ndcg_at_10(holdout, pctr_scores(holdout), ideal)
    print(f"pctr NDCG@{CUTOFF} = {pctr_ndcg:.8f}", flush=True)

    print(f"Fitting CatBoostRanker on {(~in_holdout).sum():,} rows", flush=True)
    model = fit_ranker(labeled.loc[~in_holdout], args.iterations)
    ranker_ndcg = ndcg_at_10(holdout, model.predict(holdout[FEATURES]), ideal)
    print(
        f"CatBoostRanker NDCG@{CUTOFF} = {ranker_ndcg:.8f} "
        f"(difference {ranker_ndcg - pctr_ndcg:+.8f})",
        flush=True,
    )
    del holdout

    if ranker_ndcg > pctr_ndcg:
        print(f"Refitting CatBoostRanker on all {len(labeled):,} labeled rows", flush=True)
        model = fit_ranker(labeled, args.iterations)
    else:
        print("Using pctr for the submission", flush=True)
        model = None
    del labeled

    test = read_candidates(args.test)
    scores = pctr_scores(test) if model is None else model.predict(test[FEATURES])
    write_predictions(test, scores, args.output)
    print(f"Wrote {len(test):,} scores to {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("test.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--validation-days", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    for path in (args.train, args.test):
        if not path.is_file():
            parser.error(f"Input file does not exist at {path}")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error(f"Choose a new output file in an existing directory instead of {args.output}")

    try:
        run_baseline(args)
    except (CatBoostError, ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Baseline failed: {error}\n")


if __name__ == "__main__":
    main()

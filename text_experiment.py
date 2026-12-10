"""Compare lexical and semantic features on a time-based ranking holdout."""

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
from catboost import CatBoostError

from main import FEATURES, fit_ranker, ideal_dcg_at_10, ndcg_at_10, read_candidates, validation_split
from pack_submission import CUTOFF
from text_features import (
    E5_FP16_REVISION,
    E5_REVISION,
    LEXICAL_COLUMNS,
    TextPairs,
    lexical_features,
    resolve_encoder_device,
    semantic_features,
)


def cached_semantic_features(pairs: TextPairs, train: Path, batch_size: int, device: str) -> np.ndarray:
    device = resolve_encoder_device(device)
    with train.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    cache = Path(".text-feature-cache") / f"e5-{device}-{E5_REVISION[:8]}-{E5_FP16_REVISION[:8]}-{fingerprint}.npy"
    if cache.is_file():
        try:
            scores = np.load(cache, allow_pickle=False)
            if scores.shape == (len(pairs.query_ids),) and scores.dtype == np.float32:
                print(f"Loaded cached E5 cosine scores from {cache}", flush=True)
                return scores
        except (ValueError, OSError):
            pass

    scores = semantic_features(pairs, batch_size, device)
    cache.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as staging:
        temporary_path = Path(staging.name)
    try:
        with temporary_path.open("wb") as file:
            np.save(file, scores, allow_pickle=False)
        temporary_path.replace(cache)
    finally:
        temporary_path.unlink(missing_ok=True)
    return scores


def run_experiment(args: argparse.Namespace) -> None:
    include_text = any(method != "tabular" for method in args.methods)
    labeled = read_candidates(args.train, labeled=True, include_text=include_text)
    in_holdout, cutoff = validation_split(labeled, args.validation_days)
    holdout = labeled.loc[in_holdout, ["search_id", "item_id", "target"]]
    ideal = ideal_dcg_at_10(holdout)
    print(
        f"Holdout from day {cutoff} with {len(ideal):,} searches with actions "
        f"and {len(holdout):,} candidate rows",
        flush=True,
    )
    pairs = TextPairs.from_candidates(labeled) if include_text else None
    if pairs is not None:
        labeled = labeled.drop(columns=["query", "title"])

    for method in args.methods:
        data = labeled
        feature_columns = FEATURES
        if method == "lexical":
            scores = lexical_features(pairs, (~in_holdout).to_numpy())
            data = labeled.assign(**dict(zip(LEXICAL_COLUMNS, scores.T, strict=True)))
            feature_columns = FEATURES + LEXICAL_COLUMNS
        elif method == "semantic":
            scores = cached_semantic_features(pairs, args.train, args.encode_batch_size, args.device)
            data = labeled.assign(query_title_e5_cosine=scores)
            feature_columns = FEATURES + ["query_title_e5_cosine"]

        training = data.loc[~in_holdout]
        print(f"Fitting {method} CatBoostRanker on {len(training):,} rows", flush=True)
        model = fit_ranker(training, args.iterations, feature_columns=feature_columns)
        del training
        predictions = model.predict(data.loc[in_holdout, feature_columns])
        ndcg = ndcg_at_10(holdout, predictions, ideal)
        print(f"{method} holdout NDCG@{CUTOFF} = {ndcg:.8f}", flush=True)
        del data, model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+", choices=["tabular", "lexical", "semantic"])
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--validation-days", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--encode-batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.iterations < 1 or args.encode_batch_size < 1:
        parser.error("--iterations and --encode-batch-size must be positive")
    try:
        run_experiment(args)
    except (CatBoostError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Text experiment failed: {error}\n")


if __name__ == "__main__":
    main()

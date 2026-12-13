"""Validate ranking features and ensembles, or refit them on searches with actions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from main import (
    FEATURES, LOSS, dcg_at_10, fit_ranker, ideal_dcg_at_10, read_candidates,
    validation_split, write_predictions,
)
from pack_submission import CANDIDATE_KEY, rank_candidates
from text_experiment import cached_semantic_features
from text_features import LEXICAL_COLUMNS, WORD, TextPairs, lexical_features, russian_normalize

E5 = "query_title_e5_cosine"
BASE = FEATURES + LEXICAL_COLUMNS + [E5]
RANK_COLUMNS = ["pctr", E5, "query_title_char_tfidf", "price", "item_age_days"]
RELATIVE = [f"{name}_percentile" for name in RANK_COLUMNS] + [
    "candidate_count", "pctr_gap_to_best", "e5_gap_to_best", "log_price_vs_median",
    "log_price_distance", "log_price_vs_similar", "user_price_distance",
]
RETRIEVAL = ["prefix_bm25", "prefix_idf_coverage", "query_word_count", "title_word_count"]
TITLE_PRIORS = ["title_mean_lift", "title_mean_pctr_lift", "title_min_pctr_lift", "title_max_pctr_lift"]
NEIGHBORS = ["title_peer_cosine", "nearest_title_cosine", "log_price_vs_title_peers", "title_peer_pctr"]
WORD_FEATURES = BASE + RELATIVE + RETRIEVAL
MODEL_FEATURES = {
    "baseline": BASE,
    "relative": BASE + RELATIVE,
    "retrieval": WORD_FEATURES,
    "softmax": WORD_FEATURES,
    "pairlogit": WORD_FEATURES,
    "lambdamart": WORD_FEATURES,
    # Preserve the feature order used to refit experiment #4 in DEPLOY.md.
    "deployed": FEATURES + [E5] + LEXICAL_COLUMNS,
    "title-prior": WORD_FEATURES + TITLE_PRIORS,
    "neighbors": WORD_FEATURES + TITLE_PRIORS + NEIGHBORS,
}
VARIANTS = ["baseline", "relative", "retrieval", "softmax", "title-prior", "neighbors"]
EXTRA_RANKERS = ("pairlogit", "lambdamart", "deployed")
EXTRA_BLENDS = {
    "blend-pairlogit": ("pairlogit",),
    "blend-lambdamart": ("lambdamart",),
    "blend-deployed": ("deployed",),
    "four-pairlogit": ("deployed", "pairlogit"),
    "four-lambdamart": ("deployed", "lambdamart"),
    "five": ("deployed", "pairlogit", "lambdamart"),
}
FUSIONS = ["yeti-heavy", "softmax-heavy", "reciprocal", *EXTRA_BLENDS]
RANKING_LOSSES = {
    "pairlogit": "PairLogit",
    "lambdamart": "LambdaMart:metric=NDCG;top=10",
    "softmax": "QuerySoftMax",
}


def prefix_tokens(text: str) -> list[str]:
    words = WORD.findall(russian_normalize(text))
    return [word[:5] if word.isalpha() else word for word in words]


def retrieval_features(pairs: TextPairs, fit_rows: np.ndarray) -> np.ndarray:
    vectorizer = HashingVectorizer(analyzer=prefix_tokens, n_features=2**20, norm=None,
                                   alternate_sign=False, dtype=np.float32)
    train_ids = np.unique(pairs.title_ids[fit_rows])
    train_ids = train_ids[pairs.titles.take(train_ids) != ""]
    frequency = np.zeros(vectorizer.n_features, dtype=np.int64)
    total_words = 0.0
    batch = 8192
    for start in range(0, len(train_ids), batch):
        counts = vectorizer.transform(pairs.titles.take(train_ids[start:start + batch]))
        frequency += np.bincount(counts.indices, minlength=vectorizer.n_features)
        total_words += float(counts.sum())
    mean_length = max(total_words / max(len(train_ids), 1), 1.0)
    idf = np.log1p((len(train_ids) - frequency + 0.5) / (frequency + 0.5)).astype("float32")

    queries = vectorizer.transform(pairs.queries)
    query_lengths = np.asarray(queries.sum(axis=1)).ravel()
    queries.data[:] = idf[queries.indices]
    query_weights = np.asarray(queries.sum(axis=1)).ravel()
    result = np.full((len(pairs.query_ids), len(RETRIEVAL)), np.nan, dtype="float32")
    for start in range(0, len(pairs.titles), batch):
        stop = min(start + batch, len(pairs.titles))
        titles = vectorizer.transform(pairs.titles[start:stop])
        lengths = np.asarray(titles.sum(axis=1)).ravel()
        groups = pairs.rows_for_titles(np.arange(start, stop))
        rows = np.concatenate(groups)
        local = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
        qids = pairs.query_ids[rows]
        result[rows, 2] = query_lengths[qids]
        result[rows, 3] = lengths[local]
        valid = (query_weights[qids] > 0) & (lengths[local] > 0)
        rows, local, qids = rows[valid], local[valid], qids[valid]
        presence = titles.copy()
        presence.data.fill(1.0)
        matched = queries[qids].multiply(presence[local])
        result[rows, 1] = np.asarray(matched.sum(axis=1)).ravel() / query_weights[qids]
        norm = 1.2 * (0.25 + 0.75 * lengths / mean_length)
        titles.data = 2.2 * titles.data / (titles.data + np.repeat(norm, np.diff(titles.indptr)))
        result[rows, 0] = np.asarray(queries[qids].multiply(titles[local]).sum(axis=1)).ravel()
    return result


def relative_features(frame: pd.DataFrame) -> pd.DataFrame:
    searches = frame["search_id"]
    groups = frame.groupby("search_id", sort=False)
    ranks = groups[RANK_COLUMNS].rank(method="average", pct=True).add_suffix("_percentile")
    price = np.log1p(frame["price"].where(frame["price"].ge(0)))
    median = price.groupby(searches, sort=False).transform("median")
    similar = price.where(ranks[f"{E5}_percentile"].ge(0.75))
    reference = similar.groupby(searches, sort=False).transform("median")
    return ranks.assign(
        candidate_count=groups["item_id"].transform("size"),
        pctr_gap_to_best=groups["pctr"].transform("max") - frame["pctr"],
        e5_gap_to_best=groups[E5].transform("max") - frame[E5],
        log_price_vs_median=price - median,
        log_price_distance=(price - median).abs(),
        log_price_vs_similar=price - reference,
        user_price_distance=frame["price_vs_user_logcat_median_7d"].abs(),
    ).astype("float32")


def title_prior_features(pairs: TextPairs, train: pd.DataFrame, terms) -> np.ndarray:
    """Estimate title term lift on other searches, using training labels only."""
    train_titles = pairs.title_ids[:len(train)]
    searches = train["search_id"]
    gain = train["target"]
    uniform = 1 / gain.groupby(searches, sort=False).transform("size")
    pctr = train["pctr"].fillna(0).clip(lower=0)
    pctr_mass = pctr.groupby(searches, sort=False).transform("sum").replace(0, np.nan)
    masses = np.column_stack([gain / gain.groupby(searches, sort=False).transform("sum"),
                              uniform, (pctr / pctr_mass).fillna(uniform)])

    def evidence(rows):
        by_title = np.column_stack([
            np.bincount(train_titles[rows], weights=mass[rows], minlength=len(pairs.titles))
            for mass in masses.T
        ])
        return terms.T @ by_title

    def score(stats, title_ids):
        observed, expected, expected_pctr = stats.T
        lifts = np.column_stack([np.log((observed + 5) / (expected + 5)),
                                 np.log((observed + 5) / (expected_pctr + 5))])
        ids, inverse = np.unique(title_ids, return_inverse=True)
        subset = terms[ids]
        lengths = np.diff(subset.indptr)
        usable = lengths > 0
        values = np.full((len(ids), len(TITLE_PRIORS)), np.nan, dtype="float32")
        values[usable, :2] = (subset[usable] @ lifts) / lengths[usable, None]
        offsets = subset.indptr[:-1][usable]
        residuals = lifts[subset.indices, 1]
        values[usable, 2] = np.minimum.reduceat(residuals, offsets)
        values[usable, 3] = np.maximum.reduceat(residuals, offsets)
        return values[inverse]

    all_stats = evidence(slice(None))
    folds = pd.util.hash_pandas_object(searches, index=False).to_numpy() % 5
    result = np.empty((len(pairs.title_ids), len(TITLE_PRIORS)), dtype="float32")
    for fold in np.unique(folds):
        rows = np.flatnonzero(folds == fold)
        result[rows] = score(all_stats - evidence(rows), train_titles[rows])
    result[len(train):] = score(all_stats, pairs.title_ids[len(train):])
    return result


def neighbor_features(frame: pd.DataFrame, title_ids: np.ndarray, vectors) -> np.ndarray:
    """Compare each title and price to the other candidates in its own search."""
    prices = np.log1p(frame["price"].where(frame["price"].ge(0))).to_numpy()
    pctr = frame["pctr"].to_numpy()
    result = np.full((len(frame), len(NEIGHBORS)), np.nan, dtype="float32")
    for rows in frame.groupby("search_id", sort=False).indices.values():
        if len(rows) < 2:
            continue
        titles = vectors[title_ids[rows]]
        # A local vocabulary keeps the transpose proportional to this search.
        used, columns = np.unique(titles.indices, return_inverse=True)
        titles = csr_matrix((titles.data, columns, titles.indptr), shape=(len(rows), len(used)))
        transposed = titles.T.tocsr()
        # Bound the temporary matrix even for a search with many candidates.
        for start in range(0, len(rows), 128):
            offsets = np.arange(start, min(start + 128, len(rows)))
            block = rows[offsets]
            similarities = (titles[offsets] @ transposed).toarray()
            similarities[np.arange(len(block)), offsets] = 0
            result[block, 0] = similarities.sum(axis=1) / (len(rows) - 1)
            result[block, 1] = similarities.max(axis=1)
            weights = np.square(similarities)
            for col, values in ((2, prices), (3, pctr)):
                peers = values[rows]
                valid = np.isfinite(peers)
                mass = weights @ valid.astype("float32")
                mean = (weights @ np.where(valid, peers, 0)) / np.where(mass > 0, mass, np.nan)
                result[block, col] = values[block] - mean if col == 2 else mean
    return result


def read_with_e5(path: Path, labeled: bool, device: str) -> pd.DataFrame:
    frame = read_candidates(path, labeled=labeled, include_text=True)
    scores = cached_semantic_features(TextPairs.from_candidates(frame), path, 512, device)
    return frame.assign(**{E5: scores})


def prepare(
    train_path: Path, test_path: Path | None, device: str, variants: list[str], *,
    validation_days: int = 3, keep_text: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    needed = set()
    for variant in variants:
        if variant == "blend" or variant in FUSIONS:
            needed.update(WORD_FEATURES)
        else:
            needed.update(MODEL_FEATURES[variant])
    labeled = read_with_e5(train_path, True, device)
    active = labeled.groupby("search_id", sort=False)["target"].transform("max").gt(0)
    if test_path is None:
        validation, _ = validation_split(labeled, validation_days)
        train = labeled.loc[active & ~validation]
        candidates = labeled.loc[active & validation]
        del labeled
    else:
        train = labeled.loc[active]
        del labeled
        candidates = read_with_e5(test_path, False, device)
    text_cols = ["query", "title"]
    pairs = TextPairs.from_candidates(pd.concat([train[text_cols], candidates[text_cols]], ignore_index=True))
    if not keep_text:
        train = train.drop(columns=text_cols)
        candidates = candidates.drop(columns=text_cols)
    fit_rows = np.arange(len(pairs.query_ids)) < len(train)
    names = LEXICAL_COLUMNS.copy()
    values = lexical_features(pairs, fit_rows)
    if "prefix_bm25" in needed:
        print("Computing word retrieval features", flush=True)
        names += RETRIEVAL
        values = np.column_stack([values, retrieval_features(pairs, fit_rows)])
    if TITLE_PRIORS[0] in needed:
        print("Computing out-of-fold title term statistics", flush=True)
        vectorizer = HashingVectorizer(tokenizer=prefix_tokens, token_pattern=None, lowercase=False,
                                       ngram_range=(1, 2), n_features=2**20, norm=None,
                                       alternate_sign=False, binary=True, dtype=np.float32)
        terms = vectorizer.transform(pairs.titles)
        names += TITLE_PRIORS
        values = np.column_stack([values, title_prior_features(pairs, train, terms)])
        if NEIGHBORS[0] in needed:
            print("Computing within-search title neighbors", flush=True)
            train_ids = np.unique(pairs.title_ids[:len(train)])
            df = np.bincount(terms[train_ids].indices, minlength=terms.shape[1])
            idf = (1 + np.log((1 + len(train_ids)) / (1 + df))).astype("float32")
            terms.data *= idf[terms.indices]
            vectors = normalize(terms, copy=False)
            train[NEIGHBORS] = neighbor_features(train, pairs.title_ids[:len(train)], vectors)
            candidates[NEIGHBORS] = neighbor_features(candidates, pairs.title_ids[len(train):], vectors)
    for frame, block in ((train, values[:len(train)]), (candidates, values[len(train):])):
        frame[names] = block
        if RELATIVE[0] in needed:
            frame[RELATIVE] = relative_features(frame)
    return train, candidates


def predict_variants(train, candidates, variant, checkpoints, seeds=(42,)):
    features = MODEL_FEATURES[variant]
    loss = RANKING_LOSSES.get(variant, LOSS)
    if variant == "softmax":
        gains = train["target"]
        total = gains.groupby(train["search_id"], sort=False).transform("sum")
        train = train.assign(target=gains / total)
    predictions = {}
    for trees in checkpoints:
        runs = []
        for seed in seeds:
            model = fit_ranker(train, trees, feature_columns=features, loss_function=loss, random_seed=seed)
            runs.append(model.predict(candidates[features]))
        predictions[trees] = np.mean(runs, axis=0)
    return predictions


def standardized(scores, searches):
    values = pd.Series(scores, index=searches.index)
    groups = values.groupby(searches, sort=False)
    return ((values - groups.transform("mean")) / groups.transform("std").replace(0, np.nan)).fillna(0).to_numpy()


def blend(first, second, searches):
    return (standardized(first, searches) + standardized(second, searches)) / 2


def fusion_scores(yeti, softmax, searches):
    """Combine the same two fitted rankers using scores or within-search ranks."""
    first = standardized(yeti, searches)
    second = standardized(softmax, searches)
    ranks = pd.DataFrame({"first": yeti, "second": softmax}, index=searches.index)
    ranks = ranks.groupby(searches, sort=False).rank(ascending=False, method="average")
    return {
        "yeti-heavy": (3 * first + second) / 4,
        "softmax-heavy": (first + 3 * second) / 4,
        "reciprocal": (1 / (10 + ranks)).sum(axis=1).to_numpy(),
    }


def extend_blend(base_scores, extras, searches):
    """Give each component one vote, including both standardized models in #10."""
    total = 2 * base_scores
    for scores in extras:
        total += standardized(scores, searches)
    return total / (2 + len(extras))


def validation_predictions(train, holdout, trees, variants, seeds):
    checkpoints = list(dict.fromkeys([100, trees]))
    predictions = {}
    for variant in variants:
        print(f"Evaluating {variant}", flush=True)
        if variant == "blend":
            scores = {n: blend(predictions["retrieval"][n], predictions["softmax"][n],
                               holdout["search_id"]) for n in checkpoints}
        else:
            run_seeds = (42,) if variant == "baseline" else seeds
            scores = predict_variants(train, holdout, variant, checkpoints, run_seeds)
        if variant in ("retrieval", "softmax"):
            predictions[variant] = scores
        for n, prediction in scores.items():
            yield variant, n, prediction


def fusion_predictions(train, candidates, yeti, softmax, trees, seeds, selected=None):
    searches = candidates["search_id"]
    reference = blend(yeti, softmax, searches)
    yield "blend", trees, reference
    if selected is None or selected not in EXTRA_BLENDS:
        for name, scores in fusion_scores(yeti, softmax, searches).items():
            if selected is None or name == selected:
                yield name, trees, scores
        if selected is not None:
            return

    extras = {}
    rankers = EXTRA_RANKERS if selected is None else EXTRA_BLENDS[selected]
    for variant in rankers:
        extras[variant] = predict_variants(train, candidates, variant, [100], seeds)[100]
        if selected is None:
            yield variant, 100, extras[variant]
    for name, components in EXTRA_BLENDS.items():
        if selected is None or selected == name:
            counts = f"{trees}+{trees}" + "+100" * len(components)
            extra_scores = [extras[variant] for variant in components]
            yield name, counts, extend_blend(reference, extra_scores, searches)


def predict_fusions(train, candidates, trees, seeds, selected=None):
    yeti = predict_variants(train, candidates, "retrieval", [trees], seeds)[trees]
    softmax = predict_variants(train, candidates, "softmax", [trees], seeds)[trees]
    yield from fusion_predictions(train, candidates, yeti, softmax, trees, seeds, selected)


def evaluate(holdout, predictions, *, unit="trees"):
    """Compare every run against the first prediction on exactly the same searches."""
    ideal = ideal_dcg_at_10(holdout)
    day = holdout.groupby("search_id", sort=False)["day"].max().reindex(ideal.index)
    last_day = day.max()
    if day.nunique() < 2:
        raise ValueError("Selection and final-day evaluation require two scored holdout days.")
    keys = holdout[CANDIDATE_KEY + ["target"]]
    baseline = None
    results = []
    for variant, n, prediction in predictions:
        ordered = rank_candidates(keys.assign(score=prediction))
        per_search = dcg_at_10(ordered).reindex(ideal.index, fill_value=0) / ideal
        if baseline is None:
            baseline = per_search
        delta = per_search - baseline
        selection = per_search[day < last_day].mean()
        results.append((selection, variant, n))
        print(f"RESULT {variant} {n} selection={selection:.8f} last={per_search[day == last_day].mean():.8f}"
              f" overall={per_search.mean():.8f} delta={delta.mean():+.8f}"
              f" paired_se={delta.sem():.8f}", flush=True)
    _, name, count = max(results, key=lambda result: result[0])
    print(f"Selected on days before {last_day}: {name} with {count} {unit}", flush=True)


def validate(train, holdout, trees, variants, seeds):
    evaluate(holdout, validation_predictions(train, holdout, trees, variants, seeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "compare", "submit"],
                        help="validate against #4, compare ensembles against #10, or score the test set")
    parser.add_argument("--variant", choices=[*MODEL_FEATURES, "blend", *FUSIONS])
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Average predictions across these seeds")
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("test.csv.gz"))
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("submission-ranking.csv"))
    args = parser.parse_args()
    if args.trees < 1:
        parser.error("--trees must be positive")
    if args.mode == "compare" or (args.mode == "validate" and args.variant in FUSIONS):
        if args.mode == "compare" and args.variant:
            parser.error("compare evaluates all fusion variants together")
        train, holdout = prepare(args.train, None, args.device, ["blend"])
        evaluate(holdout, predict_fusions(train, holdout, args.trees, args.seeds, args.variant))
    elif args.mode == "validate":
        variants = [*VARIANTS, "blend"]
        if args.variant == "blend":
            variants = ["baseline", "retrieval", "softmax", "blend"]
        elif args.variant:
            variants = list(dict.fromkeys(["baseline", args.variant]))
        train, holdout = prepare(args.train, None, args.device, variants)
        validate(train, holdout, args.trees, variants, args.seeds)
    else:
        args.variant = args.variant or "blend"
        if args.output.exists() or not args.output.parent.is_dir():
            parser.error("--output must be a new file in an existing directory")
        train, test = prepare(args.train, args.test, args.device, [args.variant])
        if args.variant == "blend" or args.variant in FUSIONS:
            predictions = predict_fusions(train, test, args.trees, args.seeds, args.variant)
            scores = next(values for name, _, values in predictions if name == args.variant)
        else:
            scores = predict_variants(train, test, args.variant, [args.trees], args.seeds)[args.trees]
        write_predictions(test, scores, args.output)
        print(f"Wrote {len(test):,} test scores to {args.output}", flush=True)


if __name__ == "__main__":
    main()

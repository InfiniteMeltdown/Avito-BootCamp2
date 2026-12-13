"""Test additional ranking signals against the five-model CatBoost blend."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from main import CATEGORICAL_FEATURES, fit_ranker, ideal_dcg_at_10, write_predictions
from pack_submission import CANDIDATE_KEY, align_predictions
from ranking_experiment import E5, WORD_FEATURES, evaluate, predict_fusions, prepare, standardized
from text_features import clean_text


def title_features(frame):
    """Distinguish exact matches, repeated listings, and extra title details."""
    searches = frame["search_id"]
    title = clean_text(frame["title"])
    query = clean_text(frame["query"])

    def normalized(text):
        return text.str.lower().str.replace("ё", "е").str.replace(r"[\W_]+", " ", regex=True).str.strip()

    t, q = normalized(title), normalized(query)
    position = np.fromiter((s.find(term) if term else -1 for s, term in zip(t, q)), dtype=np.int32)
    length = title.str.len().clip(lower=1)
    result = pd.DataFrame(index=frame.index)
    result["title_chars"] = length
    result["title_upper"] = title.str.count("[A-ZА-ЯЁ]") / length
    result["title_digits"] = title.str.count("[0-9]") / length
    result["title_punctuation"] = title.str.count(r"[^\w\s]") / length
    result["title_latin"] = title.str.count("[A-Za-z]") / length
    result["title_equals_query"] = (q == t) & q.ne("")
    result["phrase_position"] = np.where(position < 0, 1, position / length)
    result["title_repeat"] = t.groupby([searches, t], sort=False).transform("size")
    result["extra_chars"] = t.str.len() - q.str.len()
    result["title_length_rank"] = length.groupby(searches, sort=False).rank(pct=True)
    return result.astype("float32")


def numeric_features(frame):
    """Log-transform heavy tails and measure agreement between ranking signals."""
    searches = frame["search_id"]
    out = pd.DataFrame(index=frame.index)
    for name in ("price", "item_age_days", "user_views_7d", "user_logcat_views_7d",
                 "user_logcat_median_view_price_7d", "user_item_hours_since_view"):
        out[f"log1p_{name}"] = np.log1p(frame[name].clip(lower=0))
    out["pctr_log"] = np.log(frame["pctr"].clip(lower=1e-5))
    out["pctr_log_gap"] = out["pctr_log"].groupby(searches, sort=False).transform("max") - out["pctr_log"]
    out["pctr_rank_gap"] = frame["pctr_percentile"] - frame[f"{E5}_percentile"]
    out["pctr_vs_text"] = frame["pctr_z"] - frame[f"{E5}_z"]
    out["user_price_match"] = np.exp(-frame["user_price_distance"])
    out["price_match"] = np.exp(-frame["log_price_distance"])
    out["price_age_rank_gap"] = frame["price_percentile"] - frame["item_age_days_percentile"]
    out["new_today"] = frame["item_age_days"].lt(1)
    out["seen_item"] = frame["user_item_views_7d"].gt(0)
    return out.astype("float32")


def context_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Measure how unusual each listing is among candidates in its own search."""
    searches = frame["search_id"]
    values = frame[["pctr", E5, "query_title_char_tfidf", "prefix_bm25"]].copy()
    values["log_price"] = np.log1p(frame["price"].clip(lower=0))
    values["log_age"] = np.log1p(frame["item_age_days"].clip(lower=0))
    groups = values.groupby(searches, sort=False)
    means = groups.transform("mean")
    spread = groups.transform("std")
    z = (values - means) / spread.replace(0, np.nan)
    features = z.add_suffix("_z")
    features["mean_pctr"] = means["pctr"]
    features["pctr_spread"] = spread["pctr"]
    features["price_spread"] = spread["log_price"]
    features["e5_spread"] = spread[E5]
    features["pctr_share"] = values["pctr"] / groups["pctr"].transform("sum").replace(0, np.nan)
    features["pctr_gap_z"] = frame["pctr_gap_to_best"] / spread["pctr"].replace(0, np.nan)
    features["price_frequency"] = frame.groupby(["search_id", "price"], sort=False)["price"].transform("size")
    features["price_round_100"] = (frame["price"] % 100 == 0).astype("float32")
    features["user_price_rank"] = frame["user_price_distance"].groupby(searches, sort=False).rank(pct=True)
    for column in ("log_price", E5, "log_age"):
        # A within-search linear residual isolates the part of pctr unrelated to this signal.
        product = z["pctr"] * z[column]
        covariance = product.groupby(searches, sort=False).transform("sum")
        squares = z[column].pow(2).where(product.notna()).groupby(searches, sort=False).transform("sum")
        slope = covariance / squares.replace(0, np.nan)
        features[f"pctr_after_{column}"] = z["pctr"] - slope * z[column]
    return features.astype("float32")


def softmax_objective(train: pd.DataFrame):
    """Use each item's gain divided by the ideal DCG of its search as target mass."""
    groups = train["search_id"]
    counts = train.groupby("search_id", sort=False).size().to_numpy()
    starts = np.r_[0, counts.cumsum()[:-1]]
    target = (train["target"] / groups.map(ideal_dcg_at_10(train))).to_numpy()
    mass = np.repeat(np.add.reduceat(target, starts), counts)

    def objective(scores, dataset):
        shifted = scores - np.repeat(np.maximum.reduceat(scores, starts), counts)
        exp_scores = np.exp(shifted)
        probability = exp_scores / np.repeat(np.add.reduceat(exp_scores, starts), counts)
        gradient = mass * probability - target
        hessian = mass * probability * (1 - probability)
        return gradient, hessian

    return objective


def fit_lightgbm(train, candidates, features, objective, trees, seed=42):
    import lightgbm as lgb

    groups = train["search_id"]
    if not groups.is_monotonic_increasing:
        raise ValueError("Training rows must be sorted by search_id")
    train_x = train[features].copy()
    candidate_x = candidates[features].copy()
    for name in CATEGORICAL_FEATURES:
        train_x[name] = train_x[name].astype("category")
        candidate_x[name] = candidate_x[name].astype(train_x[name].dtype)
    data = lgb.Dataset(train_x, label=train["target"], group=train.groupby("search_id", sort=False).size())
    params = {
        "objective": softmax_objective(train) if objective == "idcg" else objective,
        "metric": "None", "label_gain": [0, 1, 2, 3], "lambdarank_truncation_level": 13,
        "num_leaves": 15, "learning_rate": 0.05, "min_data_in_leaf": 180,
        "lambda_l2": 5.0, "feature_fraction": 0.85, "seed": seed,
        "num_threads": 4, "force_col_wise": True, "verbosity": -1,
    }
    model = lgb.train(params, data, num_boost_round=max(trees))
    return {n: model.predict(candidate_x, num_iteration=n, num_threads=4) for n in trees}


def network_inputs(train, candidates, features):
    """Scale each numeric input using training rows, preserving missingness."""
    numeric = [col for col in features if col not in CATEGORICAL_FEATURES]
    missing = [col for col in numeric if train[col].isna().any()]
    categories = train["category"].value_counts().head(64).index

    def transform(frame):
        x = frame[numeric].to_numpy(dtype=np.float32, copy=True)
        mask = frame[missing].isna().to_numpy(dtype=np.float32)
        codes = pd.Categorical(frame["category"], categories=categories).codes
        onehot = np.eye(len(categories) + 1, dtype=np.float32)[codes]
        return x, mask, onehot

    x, mask, category = transform(train)
    y, other_mask, other_category = transform(candidates)
    bounds = np.nanquantile(x, [0.001, 0.999], axis=0)
    np.clip(x, *bounds, out=x)
    np.clip(y, *bounds, out=y)
    mean = np.nanmean(x, axis=0, dtype=np.float64)
    scale = np.nanstd(x, axis=0, dtype=np.float64).clip(min=1e-6)
    for matrix in (x, y):
        matrix -= mean
        matrix /= scale
        np.nan_to_num(matrix, copy=False)
        np.clip(matrix, -5, 5, out=matrix)
    return np.hstack((x, mask, category)), np.hstack((y, other_mask, other_category))


def fit_network(train, inputs, epochs, seed=42, contact_weight=1.0):
    """Train on complete searches, masking the padding before listwise softmax."""
    import torch
    from torch import nn

    if not train["search_id"].is_monotonic_increasing:
        raise ValueError("Training rows must be sorted by search_id")
    torch.manual_seed(seed)
    x, y = map(torch.from_numpy, inputs)
    lengths = torch.from_numpy(train.groupby("search_id", sort=False).size().to_numpy(copy=True))
    starts = lengths.cumsum(0) - lengths
    target = train["target"] / train["search_id"].map(ideal_dcg_at_10(train))
    if contact_weight != 1:
        contact = train.groupby("search_id", sort=False)["target"].transform("max").eq(3)
        target = target.where(~contact, target * contact_weight)
    gains = torch.from_numpy(target.to_numpy(dtype=np.float32, copy=True))
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Dropout(0.1),
        nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    predictions = {}
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for groups in torch.randperm(len(lengths)).split(128):
            position = torch.arange(lengths[groups].max())
            mask = position >= lengths[groups, None]
            rows = (starts[groups, None] + position).masked_fill(mask, 0)
            scores = model(x[rows]).squeeze(-1).masked_fill(mask, -1e9)
            loss = -(scores.log_softmax(1) * gains[rows].masked_fill(mask, 0)).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in epochs:
            model.eval()
            with torch.no_grad():
                predictions[epoch] = torch.cat([model(batch) for batch in y.split(32768)]).flatten().numpy()
    return predictions


def mean_network(train, candidates, features, epochs=6, seeds=(42, 71), contact_weight=1.0):
    import torch

    torch.set_num_threads(3)
    inputs = network_inputs(train, candidates, features)
    scores = []
    for seed in seeds:
        print(f"Fitting neural ranker, seed {seed}", flush=True)
        prediction = fit_network(train, inputs, [epochs], seed, contact_weight)[epochs]
        scores.append(standardized(prediction, candidates["search_id"]))
    return np.mean(scores, axis=0)


def mean_yeti(train, candidates, features):
    scores = []
    for seed in (42, 71):
        ranker = fit_ranker(train, 250, feature_columns=features, random_seed=seed)
        scores.append(standardized(ranker.predict(candidates[features]), candidates["search_id"]))
    return np.mean(scores, axis=0)


def reference_scores(train, candidates, saved):
    if saved is not None:
        predictions = pd.read_csv(saved, dtype=dict.fromkeys(CANDIDATE_KEY, "string"), keep_default_na=False)
        return align_predictions(candidates, predictions)["score"].to_numpy()
    models = predict_fusions(train, candidates, 300, [42], selected="five")
    return next(scores for name, _, scores in models if name == "five")


def add_features(train, candidates, feature_fn):
    for frame in (train, candidates):
        extra = feature_fn(frame)
        frame[extra.columns] = extra
    return list(extra.columns)


def compare_models(train, candidates, features, five):
    """Reproduce the additional holdout experiments without changing the submission."""
    plain = mean_network(train, candidates, WORD_FEATURES)
    yield "five+neural-original", 6, (five + plain) / 2
    yield "lightgbm-original", 60, fit_lightgbm(train, candidates, WORD_FEATURES, "idcg", [60])[60]
    scores = fit_lightgbm(train, candidates, features, "idcg", [60])[60]
    yield "lightgbm-context", 60, scores
    yield "five+lightgbm", 60, (5 * five + standardized(scores, candidates["search_id"])) / 6
    yeti = mean_yeti(train, candidates, features)
    yield "five+yeti", 250, (five + yeti) / 2
    seeds = (42, 71, 123, 2026, 17)
    neural = mean_network(train, candidates, features, seeds=seeds)
    yield "five+neural-5-seeds", 6, (five + neural) / 2
    extra = add_features(train, candidates, numeric_features) + add_features(train, candidates, title_features)
    neural = mean_network(train, candidates, features + extra, seeds=seeds)
    yield "five+neural-titles", 6, (five + neural) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "compare", "submit"])
    parser.add_argument("--train", type=Path, default=Path("train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("test.csv.gz"))
    parser.add_argument("--validation-days", type=int, default=3)
    parser.add_argument("--contact-weight", type=int, choices=[1, 2, 3], default=1,
                        help="Multiplier for the neural loss on searches containing a contact")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--base", type=Path, help="Reuse the test scores from experiment #7")
    parser.add_argument("--output", type=Path, default=Path("submission-neural.csv"))
    args = parser.parse_args()
    submit = args.mode == "submit"
    if args.base and (not submit or not args.base.is_file()):
        parser.error("--base requires submit mode and an existing CSV from experiment #7")
    if submit and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("--output must be a new file in an existing directory")
    if not submit and args.validation_days < 2:
        parser.error("Use at least two validation days to report the final day separately")

    train, candidates = prepare(
        args.train, args.test if submit else None, args.device, ["retrieval"],
        validation_days=args.validation_days, keep_text=args.mode == "compare",
    )
    features = WORD_FEATURES + add_features(train, candidates, context_features)
    five = reference_scores(train, candidates, args.base)
    neural = mean_network(train, candidates, features, contact_weight=args.contact_weight)
    # Each side already averages scores standardized separately within each search.
    combined = (five + neural) / 2
    if submit:
        write_predictions(candidates, combined, args.output)
        print(f"Wrote {len(candidates):,} test scores to {args.output}")
        return
    label = f"neural-contact-x{args.contact_weight}"
    predictions = [("five", 300, five), (label, 6, neural), ("five+" + label, 6, combined)]
    if args.mode == "compare":
        for weight in (1, 2, 3):
            if weight != args.contact_weight:
                other = mean_network(train, candidates, features, contact_weight=weight)
                predictions.append((f"five+neural-contact-x{weight}", 6, (five + other) / 2))
        predictions.extend(compare_models(train, candidates, features, five))
    evaluate(candidates, predictions, unit="training iterations")


if __name__ == "__main__":
    main()

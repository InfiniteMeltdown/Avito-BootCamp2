# Как собрать ответ для Stepik

Для лучшего результата из [EXPERIMENTS.md](EXPERIMENTS.md) выберите **№7**. Для более быстрого запуска одной модели выберите **№6**. Каждый вариант обучается с нуля. Готовые прогнозы, модели и результаты других экспериментов не нужны.

## Подготовка

1. Установите [uv](https://docs.astral.sh/uv/getting-started/installation/) и откройте PowerShell в корне проекта, где лежат `pyproject.toml` и `uv.lock`.
2. Скачайте из задания на Stepik исходные `train.csv.gz` и `test.csv.gz`. Положите оба архива в корень проекта без распаковки.
3. Подготовьте Python и зависимости.

```powershell
uv python install 3.14
uv sync --locked --extra lexical --extra semantic
```

При первом запуске нужен интернет для загрузки весов `multilingual-e5-small` с Hugging Face и PyTorch для №7. Сходство запросов и заголовков кэшируется в `.text-feature-cache`. В исходном запуске E5 использовал DirectML. Если он недоступен, скрипт выберет CPU. При смене устройства оценки могут немного отличаться.

## №7. Пять моделей CatBoost и две нейросети

**Шаг 1. Получите прогнозы.** Если в корне нет `context_experiment.py`, сразу перейдите к раскрывающемуся блоку в конце инструкции. Он заменяет только шаг 1.

Команда сама обучит пять ранкеров CatBoost и две нейросети на всех днях. Параметр `--contact-weight 2` удваивает вес выдач с контактом при обучении нейросетей. Обе части ансамбля дают по 50% итогового балла.

```powershell
uv run --locked --extra lexical --extra semantic --with torch==2.15.0 python context_experiment.py submit --contact-weight 2 --output submission-7.csv
```

Если вы видите ошибку `unexpected keyword argument 'validation_days'`, используйте тот же блок в конце инструкции.

**Шаг 2. Упакуйте прогнозы.**

```powershell
uv run --locked python pack_submission.py submission-7.csv --candidates test.csv.gz --output submission-7-top10.txt
```

Скопируйте всё содержимое `submission-7-top10.txt` в поле ответа на Stepik.

## №6. Одиночный CatBoostRanker с QuerySoftMax

Результату 0.29703 на holdout соответствует вариант `softmax` со 100 деревьями. Вариант `blend` дополнительно обучает YetiRank и даёт другой прогноз.

```powershell
uv run --locked --extra lexical --extra semantic python ranking_experiment.py submit --variant softmax --trees 100 --output submission-6.csv
uv run --locked python pack_submission.py submission-6.csv --candidates test.csv.gz --output submission-6-top10.txt
```

Для этого варианта отправьте содержимое `submission-6-top10.txt`.

## Проверка результата

В каждом CSV должно быть 979 632 строки данных с колонками `search_id,item_id,score`. Упаковщик сверяет пары с тестом, проверяет оценки и сохраняет до десяти объявлений на выдачу. Повторный запуск требует новых имён для CSV и TXT. Имя CSV должно совпадать в командах обучения и упаковки.

<details>
<summary>№7 для версии проекта без context_experiment.py</summary>

Выполните блок целиком в PowerShell после подготовки. Он использует `ranking_experiment.py` из версии `2872ecf` или новее и создаёт `submission-7.csv`. Затем выполните шаг 2 для №7.

```powershell
@'
from pathlib import Path
import numpy as np
import pandas as pd
from main import CATEGORICAL_FEATURES, ideal_dcg_at_10, write_predictions
from ranking_experiment import E5, WORD_FEATURES, prepare, predict_fusions, standardized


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


output = Path("submission-7.csv")
if output.exists():
    raise FileExistsError(output)
train, test = prepare(Path("train.csv.gz"), Path("test.csv.gz"), "auto", ["retrieval"])
for frame in (train, test):
    extra = context_features(frame)
    frame[extra.columns] = extra
features = WORD_FEATURES + list(extra.columns)
models = predict_fusions(train, test, 300, [42], selected="five")
five = next(scores for name, _, scores in models if name == "five")
neural = mean_network(train, test, features, contact_weight=2)
write_predictions(test, (five + neural) / 2, output)
'@ | uv run --locked --extra lexical --extra semantic --with torch==2.15.0 python -u -
```

</details>

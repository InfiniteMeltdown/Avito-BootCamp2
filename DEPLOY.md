# Как получить лучшее решение

Эксперимент №4 из [EXPERIMENTS.md](EXPERIMENTS.md) набрал **0.29376622 NDCG@10** на тесте. CatBoostRanker использует табличные признаки с `pctr`, лексические признаки и косинусное сходство эмбеддингов запроса и заголовка от `multilingual-e5-small`.

## Обучение и прогноз

Положите `train.csv.gz` и `test.csv.gz` в корень проекта и запустите команды оттуда в PowerShell с установленным `uv`. Для этого запуска E5 использует DirectML. При первом запуске скачиваются веса модели, а вычисленные сходства сохраняются в `.text-feature-cache`.

```powershell
@'
from pathlib import Path

import numpy as np
import pandas as pd

from main import FEATURES, fit_ranker, read_candidates, write_predictions
from text_experiment import cached_semantic_features
from text_features import LEXICAL_COLUMNS, TextPairs, lexical_features

train_path = Path("train.csv.gz")
test_path = Path("test.csv.gz")
train = read_candidates(train_path, labeled=True, include_text=True)
active = train.groupby("search_id", sort=False)["target"].transform("max").gt(0)
train_e5 = cached_semantic_features(TextPairs.from_candidates(train), train_path, 512, "gpu")
train = train.loc[active].assign(query_title_e5_cosine=train_e5[active.to_numpy()])

test = read_candidates(test_path, include_text=True)
test_e5 = cached_semantic_features(TextPairs.from_candidates(test), test_path, 512, "gpu")
test = test.assign(query_title_e5_cosine=test_e5)

text_columns = ["query", "title"]
text = pd.concat([train[text_columns], test[text_columns]], ignore_index=True)
lexical = lexical_features(TextPairs.from_candidates(text), np.arange(len(text)) < len(train))
train = train.assign(**dict(zip(LEXICAL_COLUMNS, lexical[:len(train)].T, strict=True)))
test = test.assign(**dict(zip(LEXICAL_COLUMNS, lexical[len(train):].T, strict=True)))

features = FEATURES + ["query_title_e5_cosine"] + LEXICAL_COLUMNS
model = fit_ranker(train, 100, feature_columns=features)
write_predictions(test, model.predict(test[features]), Path("submission-best.csv"))
'@ | uv run --locked --extra lexical --extra semantic python -u -
```

Команда запишет `submission-best.csv` с вещественным `score` для каждой тестовой пары.

## Отправка

```powershell
uv run --locked python pack_submission.py submission-best.csv --candidates test.csv.gz --output submission-best-top10.txt
```
"""Pairwise lexical and multilingual encoder features for search ranking."""

import re
import unicodedata
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_FP16_REPO = "Xenova/multilingual-e5-small"
E5_FP16_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
E5_MAX_LENGTH = 128
LEXICAL_COLUMNS = [
    "query_token_coverage",
    "query_number_coverage",
    "query_model_code_coverage",
    "query_title_char_tfidf",
]
WORD = re.compile(r"[^\W_]+")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass(slots=True)
class TextPairs:
    query_ids: np.ndarray
    queries: pd.Index
    title_ids: np.ndarray
    titles: pd.Index
    rows_by_title: np.ndarray
    title_offsets: np.ndarray

    @classmethod
    def from_candidates(cls, data: pd.DataFrame) -> "TextPairs":
        query_ids, queries = pd.factorize(clean_text(data["query"]))
        title_ids, titles = pd.factorize(clean_text(data["title"]))
        rows_by_title = np.argsort(title_ids, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(title_ids, minlength=len(titles)))]
        return cls(query_ids, queries, title_ids, titles, rows_by_title, offsets)

    def rows_for_titles(self, titles: np.ndarray) -> list[np.ndarray]:
        return [self.rows_by_title[self.title_offsets[i] : self.title_offsets[i + 1]] for i in titles]


def clean_text(values: pd.Series) -> pd.Series:
    return values.fillna("").str.replace("[скрыто]", "", case=False, regex=False).str.strip()


def russian_normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def lexical_tokens(text: str) -> tuple[set[str], set[str], set[str]]:
    words = set(WORD.findall(text))
    numbers = {number.replace(",", ".") for number in NUMBER.findall(text)}
    codes = {word for word in words if any(char.isalpha() for char in word) and NUMBER.search(word)}
    return words, numbers, codes


def overlap_fraction(query: set[str], title: set[str]) -> float:
    return len(query & title) / len(query) if query else np.nan


def lexical_features(pairs: TextPairs, training_rows: np.ndarray) -> np.ndarray:
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.preprocessing import normalize

    char_batch = 8192
    vectorizer = HashingVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), n_features=2**20,
        norm=None, alternate_sign=False, lowercase=False, dtype=np.float32,
    )
    train_titles = np.unique(pairs.title_ids[training_rows])
    train_titles = train_titles[pairs.titles.take(train_titles) != ""]
    document_frequency = np.zeros(vectorizer.n_features, dtype=np.int64)
    for start in range(0, len(train_titles), char_batch):
        ids = train_titles[start : start + char_batch]
        counts = vectorizer.transform([russian_normalize(text) for text in pairs.titles.take(ids)])
        document_frequency += np.bincount(counts.indices, minlength=vectorizer.n_features)
    idf = (1 + np.log((1 + len(train_titles)) / (1 + document_frequency))).astype(np.float32)

    def char_vectors(texts: list[str]):
        counts = vectorizer.transform(texts)
        counts.data *= idf[counts.indices]
        return normalize(counts, copy=False)

    queries = [russian_normalize(text) for text in pairs.queries]
    query_tokens = [lexical_tokens(text) for text in queries]
    query_vectors = char_vectors(queries)
    has_query = np.asarray(pairs.queries != "")
    features = np.full((len(pairs.query_ids), len(LEXICAL_COLUMNS)), np.nan, dtype=np.float32)
    print(f"Fitted character IDF on {len(train_titles):,} training titles", flush=True)

    for start in range(0, len(pairs.titles), char_batch):
        stop = min(start + char_batch, len(pairs.titles))
        titles = [russian_normalize(text) for text in pairs.titles[start:stop]]
        groups = pairs.rows_for_titles(np.arange(start, stop))
        for title, rows in zip(titles, groups, strict=True):
            if not title:
                continue
            title_tokens = lexical_tokens(title)
            for row in rows:
                query = query_tokens[pairs.query_ids[row]]
                features[row, :3] = [overlap_fraction(q, t) for q, t in zip(query, title_tokens, strict=True)]

        rows = np.concatenate(groups)
        title_by_row = np.repeat(np.arange(len(groups)), list(map(len, groups)))
        query_by_row = pairs.query_ids[rows]
        valid = has_query[query_by_row] & (np.asarray(titles) != "")[title_by_row]
        title_vectors = char_vectors(titles)
        cosine = query_vectors[query_by_row[valid]].multiply(title_vectors[title_by_row[valid]])
        features[rows[valid], 3] = np.asarray(cosine.sum(axis=1)).ravel()
        if stop == len(pairs.titles) or stop // 200_000 > start // 200_000:
            print(f"Lexical features for {stop:,} of {len(pairs.titles):,} distinct titles", flush=True)
    return features


def resolve_encoder_device(device: str) -> str:
    import onnxruntime as ort

    gpu_available = "DmlExecutionProvider" in ort.get_available_providers()
    if device == "auto":
        return "gpu" if gpu_available else "cpu"
    if device == "gpu" and not gpu_available:
        raise ValueError("The ONNX Runtime DirectML provider is unavailable.")
    return device


def semantic_features(pairs: TextPairs, batch_size: int, device: str) -> np.ndarray:
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    device = resolve_encoder_device(device)
    tokenizer_path = hf_hub_download(E5_MODEL, "tokenizer.json", revision=E5_REVISION)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.enable_truncation(max_length=E5_MAX_LENGTH)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>", pad_to_multiple_of=8)
    options = ort.SessionOptions()
    providers = ["CPUExecutionProvider"]
    if device == "gpu":
        model_path = hf_hub_download(E5_FP16_REPO, "onnx/model_fp16.onnx", revision=E5_FP16_REVISION)
        options.enable_mem_pattern = False
        providers.insert(0, "DmlExecutionProvider")
    else:
        model_path = hf_hub_download(E5_MODEL, "onnx/model.onnx", revision=E5_REVISION)
    model = ort.InferenceSession(model_path, sess_options=options, providers=providers)
    input_names = {item.name for item in model.get_inputs()}
    print(f"Encoding with {E5_MODEL} via {model.get_providers()[0]}", flush=True)

    def encode(texts: pd.Index, prefix: str) -> np.ndarray:
        batch = tokenizer.encode_batch([prefix + text for text in texts])
        inputs = {
            "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in batch], dtype=np.int64),
        }
        if "token_type_ids" in input_names:
            inputs["token_type_ids"] = np.asarray([item.type_ids for item in batch], dtype=np.int64)
        hidden = model.run(["last_hidden_state"], inputs)[0].astype(np.float32, copy=False)
        pooled = np.einsum("ijk,ij->ik", hidden, inputs["attention_mask"].astype(np.float32))
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

    query_order = np.argsort(pairs.queries.str.len().to_numpy(), kind="stable")
    title_order = np.argsort(pairs.titles.str.len().to_numpy(), kind="stable")
    has_query = np.asarray(pairs.queries != "")
    has_title = np.asarray(pairs.titles != "")
    scores = np.full(len(pairs.query_ids), np.nan, dtype=np.float32)
    queries = np.empty((len(pairs.queries), 384), dtype=np.float32)
    for start in range(0, len(query_order), batch_size):
        ids = query_order[start : start + batch_size]
        queries[ids] = encode(pairs.queries.take(ids), "query: ")
    print(f"Encoded {len(query_order):,} distinct queries", flush=True)

    start_time = perf_counter()
    for start in range(0, len(title_order), batch_size):
        ids = title_order[start : start + batch_size]
        titles = encode(pairs.titles.take(ids), "passage: ")
        groups = pairs.rows_for_titles(ids)
        rows = np.concatenate(groups)
        title_by_row = np.repeat(np.arange(len(groups)), list(map(len, groups)))
        query_by_row = pairs.query_ids[rows]
        valid = has_query[query_by_row] & has_title[ids[title_by_row]]
        scores[rows[valid]] = np.einsum(
            "ij,ij->i", queries[query_by_row[valid]], titles[title_by_row[valid]]
        )
        stop = start + len(ids)
        if stop == len(title_order) or stop // 50_000 > start // 50_000:
            rate = stop / (perf_counter() - start_time)
            print(f"E5 features for {stop:,} of {len(title_order):,} titles at {rate:,.0f} titles/s", flush=True)
    if not np.isfinite(scores[has_query[pairs.query_ids] & has_title[pairs.title_ids]]).all():
        raise ValueError("E5 produced non-finite similarities for nonempty text pairs.")
    return scores

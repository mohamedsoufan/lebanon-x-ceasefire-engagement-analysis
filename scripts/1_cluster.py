import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE     = Path(__file__).resolve().parent.parent
RAW_DIR  = BASE / "raw"
OUT_FILE = BASE / "processed" / "posts_clustered.csv"

SIMILARITY_THRESHOLD = 0.72


def extract_username(raw: dict) -> str:
    url = raw.get("url") or raw.get("twitterUrl") or ""
    parts = url.rstrip("/").split("/")
    try:
        idx = parts.index("status")
        return parts[idx - 1]
    except (ValueError, IndexError):
        return "unknown"


def post_type(raw: dict) -> str:
    if raw.get("isRetweet"):
        return "retweet"
    if raw.get("isQuote"):
        return "quote"
    # isReply not in Apify output — infer from leading mention
    text = raw.get("text") or ""
    if text.startswith("@"):
        return "reply"
    return "original"


def normalize_arabic(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[\u0617-\u061A\u064B-\u0652]', '', text)  # diacritics
    text = re.sub(r'[أإآٱ]', 'ا', text)                        # alef variants
    text = re.sub(r'[ىئ]', 'ي', text)                          # ya variants
    text = text.replace('ة', 'ه')                               # ta marbuta
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def parse_post(raw: dict) -> dict:
    return {
        "post_id":    str(raw.get("id") or raw.get("id_str") or ""),
        "text":       raw.get("text") or raw.get("full_text") or "",
        "created_at": raw.get("createdAt") or raw.get("created_at") or "",
        "username":   extract_username(raw),
        "likes":      int(raw.get("likeCount")     or 0),
        "reposts":    int(raw.get("retweetCount")  or 0),
        "replies":    int(raw.get("replyCount")    or 0),
        "quotes":     int(raw.get("quoteCount")    or 0),
        "bookmarks":  int(raw.get("bookmarkCount") or 0),
        "post_type":  post_type(raw),
    }


def cluster_originals(df: pd.DataFrame) -> pd.DataFrame:
    originals = df[df["post_type"] == "original"].copy().reset_index(drop=True)
    texts = originals["text_norm"].tolist()
    n     = len(texts)

    if n == 0:
        originals["cluster_id"] = pd.Series(dtype=int)
        return originals

    print(f"  Vectorizing {n} original posts...")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=30_000)
    mat = vec.fit_transform(texts)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    BATCH = 2000
    print(f"  Pairwise similarity (batch={BATCH})...")
    for start in range(0, n, BATCH):
        end   = min(start + BATCH, n)
        block = cosine_similarity(mat[start:end], mat)
        rows, cols = np.where(block >= SIMILARITY_THRESHOLD)
        for r, c in zip(rows, cols):
            i, j = start + int(r), int(c)
            if i != j:
                union(i, j)

    roots    = [find(i) for i in range(n)]
    root_map = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    originals["cluster_id"] = [root_map[r] for r in roots]

    originals = originals.sort_values("created_at")
    originals["is_first_in_cluster"] = ~originals.duplicated(subset="cluster_id", keep="first")

    return originals


def main():
    json_files = list(RAW_DIR.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {RAW_DIR}")

    all_raw = []
    for f in json_files:
        print(f"Loading {f.name}...")
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data = data.get("data") or data.get("results") or list(data.values())[0]
        all_raw.extend(data)

    print(f"Total raw posts: {len(all_raw)}")

    records = [parse_post(p) for p in all_raw]
    df      = pd.DataFrame(records).drop_duplicates(subset="post_id")
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["text_norm"]  = df["text"].apply(normalize_arabic)

    print(f"After dedup: {len(df)} posts")
    for t, n in df["post_type"].value_counts().items():
        print(f"  {t:10s}: {n:,}")

    print("Clustering original posts...")
    originals  = cluster_originals(df)
    n_clusters = originals["cluster_id"].nunique()
    print(f"  {n_clusters} unique clusters from {len(originals)} originals")

    df = df.merge(
        originals[["post_id", "cluster_id", "is_first_in_cluster"]],
        on="post_id", how="left"
    )

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Saved -> {OUT_FILE}")


if __name__ == "__main__":
    main()

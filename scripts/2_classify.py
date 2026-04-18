from pathlib import Path
import pandas as pd

BASE       = Path(__file__).resolve().parent.parent
IN_FILE    = BASE / "processed" / "posts_clustered.csv"
MEDIA_LIST = BASE / "data" / "media_accounts.txt"
OUT_POSTS  = BASE / "processed" / "posts_classified.csv"
OUT_REVIEW = BASE / "output" / "top_accounts_for_review.csv"

TOP_N = 100


def load_media_accounts(path: Path) -> set:
    if not path.exists():
        print(f"  WARNING: {path} not found")
        return set()
    with open(path, encoding="utf-8") as f:
        return {
            line.strip().lstrip("@").lower()
            for line in f
            if line.strip() and not line.startswith("#")
        }


def main():
    print(f"Loading {IN_FILE}...")
    df = pd.read_csv(IN_FILE)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")

    media_set = load_media_accounts(MEDIA_LIST)
    df["username_lower"] = df["username"].str.lower().str.strip()
    df["account_type"]   = df["username_lower"].apply(
        lambda u: "media" if u in media_set else "unknown"
    )
    df.drop(columns=["username_lower"], inplace=True)

    auto_labeled = (df["account_type"] == "media").sum()
    print(f"  Auto-labeled {auto_labeled} posts from "
          f"{df[df['account_type']=='media']['username'].nunique()} known media accounts")

    df["engagement"] = df["likes"] + df["reposts"] + df["replies"]

    top_accounts = (
        df.groupby("username")
        .agg(
            post_count =("post_id",     "count"),
            orig_count =("post_type",   lambda x: (x == "original").sum()),
            rt_count   =("post_type",   lambda x: (x == "retweet").sum()),
            total_eng  =("engagement",  "sum"),
            median_eng =("engagement",  "median"),
            auto_type  =("account_type","first"),
        )
        .reset_index()
        .sort_values("total_eng", ascending=False)
        .head(TOP_N)
    )

    top_accounts["account_type"] = top_accounts["auto_type"].replace("unknown", "")
    top_accounts.drop(columns=["auto_type"], inplace=True)
    top_accounts.rename(columns={
        "post_count": "total_posts",
        "orig_count": "original_posts",
        "rt_count":   "retweet_posts",
        "total_eng":  "total_engagement",
        "median_eng": "median_engagement",
    }, inplace=True)

    OUT_REVIEW.parent.mkdir(parents=True, exist_ok=True)
    top_accounts.to_csv(OUT_REVIEW, index=False, encoding="utf-8-sig")
    print(f"  Top {TOP_N} accounts -> {OUT_REVIEW}")
    print("  Fill in 'account_type' (media / non-media / official), then run 3_confirm.py")
    print(top_accounts[["username", "total_posts", "total_engagement", "account_type"]]
          .head(10).to_string(index=False))

    df.to_csv(OUT_POSTS, index=False, encoding="utf-8-sig")
    print(f"\nSaved -> {OUT_POSTS}")


if __name__ == "__main__":
    main()

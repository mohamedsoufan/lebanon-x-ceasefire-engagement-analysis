from pathlib import Path
import pandas as pd
import numpy as np

BASE          = Path(__file__).resolve().parent.parent
IN_FILE       = BASE / "processed" / "posts_classified.csv"
MANUAL_LABELS = BASE / "output" / "top_accounts_for_review.csv"
OUT_POSTS     = BASE / "processed" / "posts_confirmed.csv"
OUT_CLUSTERS  = BASE / "processed" / "cluster_summary.csv"

CONFIRM_WINDOW_H = 6


def merge_manual_labels(df: pd.DataFrame) -> pd.DataFrame:
    if not MANUAL_LABELS.exists():
        return df

    manual = pd.read_csv(MANUAL_LABELS, usecols=["username", "account_type"])
    manual = manual[manual["account_type"].notna() & (manual["account_type"].str.strip() != "")]
    manual["username_lower"] = manual["username"].str.lower().str.strip()
    manual["account_type"]   = manual["account_type"].str.strip().str.lower()

    label_map = dict(zip(manual["username_lower"], manual["account_type"]))

    updated = 0
    for idx, row in df.iterrows():
        key = str(row["username"]).lower().strip()
        if key in label_map:
            df.at[idx, "account_type"] = label_map[key]
            updated += 1

    print(f"  Merged {updated} manual labels")
    return df


def build_cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    originals = df[df["post_type"] == "original"].copy()
    rows = []

    for cid, group in originals.groupby("cluster_id"):
        group       = group.sort_values("created_at")
        first_seen  = group["created_at"].min()
        total_posts = len(group)
        total_eng   = (group["likes"] + group["reposts"] + group["replies"]).sum()
        media_posts = group[group["account_type"] == "media"]

        window_end   = first_seen + pd.Timedelta(hours=CONFIRM_WINDOW_H)
        media_in_win = media_posts[media_posts["created_at"] <= window_end]

        if len(media_in_win) > 0:
            confirmation    = "confirmed"
            time_to_confirm = (media_in_win["created_at"].min() - first_seen).total_seconds() / 3600
        else:
            confirmation    = "unconfirmed"
            time_to_confirm = np.nan

        first_row = group.iloc[0]
        rows.append({
            "cluster_id":         cid,
            "total_orig_posts":   total_posts,
            "first_seen":         first_seen,
            "first_account":      first_row["username"],
            "first_account_type": first_row["account_type"],
            "confirmation":       confirmation,
            "time_to_confirm_h":  round(time_to_confirm, 2) if not np.isnan(time_to_confirm) else np.nan,
            "total_engagement":   int(total_eng),
            "sample_text":        first_row["text"][:120],
        })

    return pd.DataFrame(rows)


def main():
    print(f"Loading {IN_FILE}...")
    df = pd.read_csv(IN_FILE)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")

    print("Merging manual labels...")
    df = merge_manual_labels(df)

    media_count = (df["account_type"] == "media").sum()
    print(f"  Posts labeled as media: {media_count}")
    if media_count == 0:
        print("  WARNING: No media accounts found — all clusters will be unconfirmed.")
        print("  Fill in top_accounts_for_review.csv and re-run.")

    originals  = df[df["post_type"] == "original"]
    valid_orig = originals[originals["cluster_id"].notna()]
    print(f"Running confirmation on {valid_orig['cluster_id'].nunique()} clusters...")
    cluster_df = build_cluster_summary(valid_orig)

    for label, n in cluster_df["confirmation"].value_counts().items():
        print(f"  {label:15s}: {n:,} ({n/len(cluster_df)*100:.1f}%)")

    df = df.merge(
        cluster_df[["cluster_id", "confirmation", "time_to_confirm_h"]],
        on="cluster_id", how="left"
    )

    df.to_csv(OUT_POSTS, index=False, encoding="utf-8-sig")
    cluster_df.to_csv(OUT_CLUSTERS, index=False, encoding="utf-8-sig")
    print(f"\nPosts    -> {OUT_POSTS}")
    print(f"Clusters -> {OUT_CLUSTERS}")


if __name__ == "__main__":
    main()

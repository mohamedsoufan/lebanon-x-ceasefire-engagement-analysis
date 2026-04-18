from pathlib import Path
import pandas as pd
import numpy as np

BASE        = Path(__file__).resolve().parent.parent
IN_POSTS    = BASE / "processed" / "posts_confirmed.csv"
IN_CLUSTERS = BASE / "processed" / "cluster_summary.csv"
OUT_DIR     = BASE / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pct(num, den):
    return round(num / den * 100, 1) if den else 0.0


def eng(df):
    return df["likes"] + df["reposts"] + df["replies"]


def concentration(series: pd.Series, top_frac: float) -> float:
    by_account = series.sort_values(ascending=False)
    n_top      = max(1, int(np.ceil(len(by_account) * top_frac)))
    return pct(by_account.iloc[:n_top].sum(), by_account.sum())


def main():
    posts    = pd.read_csv(IN_POSTS)
    clusters = pd.read_csv(IN_CLUSTERS)

    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True, errors="coerce")
    posts["eng"]        = eng(posts)

    originals = posts[posts["post_type"] == "original"].copy()
    full      = posts.copy()

    m = {}

    n_orig      = len(originals)
    n_clusters  = originals["cluster_id"].nunique()
    first_posts = originals[originals["is_first_in_cluster"] == True]
    dup_orig    = n_orig - len(first_posts)

    m["L1_total_original_posts"]    = n_orig
    m["L1_unique_claim_clusters"]   = int(n_clusters)
    m["L1_duplicate_originals"]     = int(dup_orig)
    m["L1_pct_duplicate_originals"] = pct(dup_orig, n_orig)
    m["L1_avg_posts_per_cluster"]   = round(n_orig / n_clusters, 1) if n_clusters else 0

    orig_eng_total = originals["eng"].sum()
    m["L1_total_engagement_originals"] = int(orig_eng_total)
    m["L1_median_eng_per_post"]        = int(originals["eng"].median())
    m["L1_mean_eng_per_post"]          = round(originals["eng"].mean(), 1)

    cluster_eng = originals.groupby("cluster_id")["eng"].sum()
    m["L1_median_eng_per_cluster"] = int(cluster_eng.median())
    m["L1_mean_eng_per_cluster"]   = round(cluster_eng.mean(), 1)

    conf   = originals[originals["confirmation"] == "confirmed"]
    unconf = originals[originals["confirmation"] == "unconfirmed"]

    m["L1_confirmed_posts"]        = len(conf)
    m["L1_unconfirmed_posts"]      = len(unconf)
    m["L1_pct_unconfirmed_posts"]  = pct(len(unconf), n_orig)
    m["L1_confirmed_engagement"]   = int(conf["eng"].sum())
    m["L1_unconfirmed_engagement"] = int(unconf["eng"].sum())
    m["L1_pct_eng_unconfirmed"]    = pct(unconf["eng"].sum(), orig_eng_total)

    n_conf_cl   = clusters[clusters["confirmation"] == "confirmed"].shape[0]
    n_unconf_cl = clusters[clusters["confirmation"] == "unconfirmed"].shape[0]
    m["L1_confirmed_clusters"]       = int(n_conf_cl)
    m["L1_unconfirmed_clusters"]     = int(n_unconf_cl)
    m["L1_pct_unconfirmed_clusters"] = pct(n_unconf_cl, len(clusters))

    conf_cl = clusters[clusters["confirmation"] == "confirmed"]["time_to_confirm_h"].dropna()
    if len(conf_cl):
        m["L1_median_time_to_confirm_h"] = round(conf_cl.median(), 2)
        m["L1_mean_time_to_confirm_h"]   = round(conf_cl.mean(), 2)
    else:
        m["L1_median_time_to_confirm_h"] = np.nan
        m["L1_mean_time_to_confirm_h"]   = np.nan

    if "account_type" in originals.columns:
        for atype in ["media", "non-media", "official"]:
            sub = originals[originals["account_type"] == atype]
            m[f"L1_posts_{atype.replace('-','_')}"]      = len(sub)
            m[f"L1_pct_posts_{atype.replace('-','_')}"]  = pct(len(sub), n_orig)
            m[f"L1_engagement_{atype.replace('-','_')}"] = int(sub["eng"].sum())
            m[f"L1_pct_eng_{atype.replace('-','_')}"]    = pct(sub["eng"].sum(), orig_eng_total)

    total_posts = len(full)
    total_eng   = full["eng"].sum()
    n_retweets  = (full["post_type"] == "retweet").sum()
    n_quotes    = (full["post_type"] == "quote").sum()
    n_replies   = (full["post_type"] == "reply").sum()

    m["L2_total_posts"]      = total_posts
    m["L2_original_posts"]   = n_orig
    m["L2_retweets"]         = int(n_retweets)
    m["L2_quotes"]           = int(n_quotes)
    m["L2_replies"]          = int(n_replies)
    m["L2_pct_retweets"]     = pct(n_retweets, total_posts)
    m["L2_total_engagement"] = int(total_eng)

    m["L2_total_reposts_on_originals"] = int(originals["reposts"].sum())
    m["L2_median_reposts_per_orig"]    = int(originals["reposts"].median())
    m["L2_mean_reposts_per_orig"]      = round(originals["reposts"].mean(), 1)

    top_cluster_eng = cluster_eng.sort_values(ascending=False)
    total_cl_eng    = top_cluster_eng.sum()
    m["L2_top1pct_clusters_eng_share"]  = pct(top_cluster_eng.iloc[:max(1, int(np.ceil(len(top_cluster_eng)*0.01)))].sum(), total_cl_eng)
    m["L2_top5pct_clusters_eng_share"]  = pct(top_cluster_eng.iloc[:max(1, int(np.ceil(len(top_cluster_eng)*0.05)))].sum(), total_cl_eng)
    m["L2_top10pct_clusters_eng_share"] = pct(top_cluster_eng.iloc[:max(1, int(np.ceil(len(top_cluster_eng)*0.10)))].sum(), total_cl_eng)

    acct_eng = full.groupby("username")["eng"].sum()
    m["L2_unique_accounts"]             = int(len(acct_eng))
    m["L2_top1pct_accounts_eng_share"]  = concentration(acct_eng, 0.01)
    m["L2_top5pct_accounts_eng_share"]  = concentration(acct_eng, 0.05)
    m["L2_top10pct_accounts_eng_share"] = concentration(acct_eng, 0.10)

    pd.DataFrame(list(m.items()), columns=["metric", "value"]).to_csv(
        OUT_DIR / "metrics.csv", index=False, encoding="utf-8-sig"
    )

    top_claims = (
        clusters.sort_values("total_engagement", ascending=False)
        .head(20)
        [["cluster_id", "total_orig_posts", "first_account", "confirmation",
          "time_to_confirm_h", "total_engagement", "sample_text"]]
    )
    top_claims.to_csv(OUT_DIR / "top_claims.csv", index=False, encoding="utf-8-sig")

    top_creators = (
        originals.groupby("username")
        .agg(
            orig_posts   =("post_id",     "count"),
            total_eng    =("eng",         "sum"),
            median_eng   =("eng",         "median"),
            account_type =("account_type","first"),
        )
        .reset_index()
        .sort_values("total_eng", ascending=False)
        .head(50)
    )
    top_creators.to_csv(OUT_DIR / "top_creators.csv", index=False, encoding="utf-8-sig")

    summary = f"""
================================================================================
  CEASEFIRE VIOLATION CLAIMS — X PLATFORM ANALYSIS
  Lebanon ceasefire · 48-hour window (Apr 16-18, 2026)
================================================================================

LAYER 1: ORIGINAL POSTS
------------------------------------------------------------------------
  Total original posts          : {m['L1_total_original_posts']:,}
  Unique claim clusters         : {m['L1_unique_claim_clusters']:,}
  Duplicate originals           : {m['L1_duplicate_originals']:,}  ({m['L1_pct_duplicate_originals']}%)
  Avg posts per cluster         : {m['L1_avg_posts_per_cluster']}

  Total engagement (originals)  : {m['L1_total_engagement_originals']:,}
  Median engagement per post    : {m['L1_median_eng_per_post']:,}
  Median engagement per cluster : {m['L1_median_eng_per_cluster']:,}

  Confirmed clusters            : {m['L1_confirmed_clusters']:,}  ({100-m['L1_pct_unconfirmed_clusters']:.1f}%)
  Unconfirmed clusters          : {m['L1_unconfirmed_clusters']:,}  ({m['L1_pct_unconfirmed_clusters']}%)
  Unconfirmed posts             : {m['L1_unconfirmed_posts']:,}  ({m['L1_pct_unconfirmed_posts']}%)
  Engagement on unconfirmed     : {m['L1_pct_eng_unconfirmed']}% of total
  Median time to confirm        : {m['L1_median_time_to_confirm_h']} h

LAYER 2: FULL DATASET (incl. retweets)
------------------------------------------------------------------------
  Total posts                   : {m['L2_total_posts']:,}
  Originals                     : {m['L2_original_posts']:,}
  Retweets                      : {m['L2_retweets']:,}  ({m['L2_pct_retweets']}%)
  Quotes                        : {m['L2_quotes']:,}
  Replies                       : {m['L2_replies']:,}
  Total engagement              : {m['L2_total_engagement']:,}

  Repost amplification
    Total reposts on originals  : {m['L2_total_reposts_on_originals']:,}
    Median reposts per original : {m['L2_median_reposts_per_orig']:,}

  Engagement concentration (by cluster)
    Top  1% of clusters         : {m['L2_top1pct_clusters_eng_share']}% of engagement
    Top  5% of clusters         : {m['L2_top5pct_clusters_eng_share']}% of engagement
    Top 10% of clusters         : {m['L2_top10pct_clusters_eng_share']}% of engagement

  Engagement concentration (by account)
    Unique accounts             : {m['L2_unique_accounts']:,}
    Top  1% of accounts         : {m['L2_top1pct_accounts_eng_share']}% of engagement
    Top  5% of accounts         : {m['L2_top5pct_accounts_eng_share']}% of engagement
    Top 10% of accounts         : {m['L2_top10pct_accounts_eng_share']}% of engagement

================================================================================
KEY FINDING
  {m['L1_pct_eng_unconfirmed']}% of engagement on original posts went to claims
  never confirmed by credible media within 6 hours.
  {m['L2_pct_retweets']}% of all collected posts were retweets.
  Top 5% of accounts captured {m['L2_top5pct_accounts_eng_share']}% of all engagement.
================================================================================
""".strip()

    print(summary)
    (OUT_DIR / "analysis_summary.txt").write_text(summary, encoding="utf-8")
    print(f"\nMetrics    -> {OUT_DIR / 'metrics.csv'}")
    print(f"Top claims -> {OUT_DIR / 'top_claims.csv'}")
    print(f"Creators   -> {OUT_DIR / 'top_creators.csv'}")


if __name__ == "__main__":
    main()

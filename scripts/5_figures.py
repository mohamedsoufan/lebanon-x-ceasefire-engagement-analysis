from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates

BASE        = Path(__file__).resolve().parent.parent
IN_POSTS    = BASE / "processed" / "posts_confirmed.csv"
IN_CLUSTERS = BASE / "processed" / "cluster_summary.csv"
FIG_DIR     = BASE / "output" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_ORIG   = "#1565C0"
C_RT     = "#EF6C00"
C_QUOTE  = "#6A1B9A"
C_REPLY  = "#2E7D32"
C_CONF   = "#388E3C"
C_UNCONF = "#C62828"
BG       = "#FAFAFA"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   BG,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.family":      "DejaVu Sans",
    "font.size":        11,
})


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def fig_volume(originals):
    originals["hour"] = originals["created_at"].dt.floor("h")
    hourly = originals.groupby("hour").size().reset_index(name="posts")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(hourly["hour"], hourly["posts"], width=0.03, color=C_ORIG, alpha=0.85)
    ax.set_title("Original Posts per Hour", fontweight="bold", fontsize=13)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Posts")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.autofmt_xdate()
    save(fig, "fig1_claim_volume_hourly.png")


def fig_top_claims(clusters):
    top = clusters.nlargest(15, "total_engagement").copy()
    top["label"] = top["sample_text"].str[:50] + "..."
    top["color"] = top["confirmation"].map({"confirmed": C_CONF, "unconfirmed": C_UNCONF})

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(top)), top["total_engagement"], color=top["color"], alpha=0.85)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["label"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Total Engagement (likes + reposts + replies)")
    ax.set_title("Top 15 Claims by Engagement\n(green = confirmed, red = unconfirmed)",
                 fontweight="bold", fontsize=12)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color=C_CONF,   label="Confirmed"),
        Patch(color=C_UNCONF, label="Unconfirmed"),
    ], loc="lower right")
    save(fig, "fig2_top_claims_engagement.png")


def fig_confirmation(originals):
    originals = originals[originals["confirmation"].notna()].copy()
    originals["eng"] = originals["likes"] + originals["reposts"] + originals["replies"]

    post_counts = originals["confirmation"].value_counts()
    eng_totals  = originals.groupby("confirmation")["eng"].sum()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, title in [
        (axes[0], post_counts, "Posts"),
        (axes[1], eng_totals,  "Engagement"),
    ]:
        colors = [C_CONF if l == "confirmed" else C_UNCONF for l in data.index]
        _, _, autos = ax.pie(
            data.values,
            labels=[l.capitalize() for l in data.index],
            colors=colors,
            autopct="%1.1f%%",
            startangle=140,
            wedgeprops=dict(edgecolor="white", linewidth=2),
        )
        for a in autos:
            a.set_fontsize(11)
            a.set_fontweight("bold")
        ax.set_title(title, fontsize=12, fontweight="bold")

    fig.suptitle("Confirmed vs Unconfirmed Claims (original posts)",
                 fontsize=13, fontweight="bold", y=1.02)
    save(fig, "fig3_confirmed_vs_unconfirmed.png")


def fig_post_types(posts):
    counts = posts["post_type"].value_counts()
    colors = {"original": C_ORIG, "retweet": C_RT, "quote": C_QUOTE, "reply": C_REPLY}
    c = [colors.get(l, "#90A4AE") for l in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=c, alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + counts.max() * 0.01,
                f"{v:,}", ha="center", va="bottom", fontsize=10)
    ax.set_title("Post Type Breakdown (full dataset)", fontweight="bold", fontsize=12)
    ax.set_ylabel("Number of posts")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    save(fig, "fig4_post_type_breakdown.png")


def fig_concentration(posts, clusters):
    posts["eng"] = posts["likes"] + posts["reposts"] + posts["replies"]
    originals    = posts[posts["post_type"] == "original"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Engagement Concentration", fontsize=13, fontweight="bold")

    for ax, series, title in [
        (axes[0], posts.groupby("username")["eng"].sum(),       "By Account (full dataset)"),
        (axes[1], originals.groupby("cluster_id")["eng"].sum(), "By Claim Cluster (originals)"),
    ]:
        sorted_s = series.sort_values()
        n = len(sorted_s)
        x = np.arange(1, n + 1) / n * 100
        y = sorted_s.cumsum() / sorted_s.sum() * 100

        ax.plot(x, y, color="#6A1B9A", linewidth=2.5, label="Actual")
        ax.plot([0, 100], [0, 100], "k--", linewidth=1, alpha=0.4, label="Equal distribution")
        ax.fill_between(x, y, x, alpha=0.1, color="#6A1B9A")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cumulative % (ranked by engagement)")
        ax.set_ylabel("Cumulative % of engagement")
        ax.xaxis.set_major_formatter(mticker.PercentFormatter())
        ax.yaxis.set_major_formatter(mticker.PercentFormatter())
        ax.legend(fontsize=9)

    save(fig, "fig5_engagement_concentration.png")


def main():
    posts    = pd.read_csv(IN_POSTS)
    clusters = pd.read_csv(IN_CLUSTERS)
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True, errors="coerce")

    originals = posts[posts["post_type"] == "original"].copy()

    print("Generating figures:")
    fig_volume(originals.copy())
    fig_top_claims(clusters.copy())
    fig_confirmation(originals.copy())
    fig_post_types(posts.copy())
    fig_concentration(posts.copy(), clusters.copy())
    print(f"\nAll figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()

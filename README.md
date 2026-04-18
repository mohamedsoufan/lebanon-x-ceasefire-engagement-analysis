# Ceasefire Violation Claims on X — Lebanon, April 2026

Analysis of Arabic-language posts on X during the 48 hours following Lebanon's ceasefire announcement (April 16–18, 2026). **1,442 posts · ~800 accounts · 1,074 claim clusters.**

---

## Key Findings

- **5% of accounts generated 60.8% of all engagement.** The remaining 95% accounted for less than 40%.
- **Ceasefire narrative outperformed violation reporting 2.3×.** Posts about the ceasefire itself captured 66.6% of engagement; on-the-ground violation reports captured 28.6%.
- **35.5% of posts were near-duplicate repeats.** The same claims, reworded slightly, posted across multiple accounts within short windows.
- **18 Lebanese media outlets reported the same verified shelling incident. Combined engagement: 26 interactions.** A single commentary account covering Hezbollah's military record collected thousands.

---

## Preview

![Engagement concentration Lorenz curve](assets/preview.png)

---

## Replication

**Requirements**
```
pip install -r requirements.txt
```

**Data**

Drop your Apify tweet-scraper JSON export(s) into `raw/`. The raw data is not included in this repository — redistribution of X post data is not permitted under X's Terms of Service.

**Run in order**

```bash
python scripts/1_cluster.py      # parse, normalize, cluster original posts
python scripts/2_classify.py     # auto-label known media accounts
```

Then open `output/top_accounts_for_review.csv` and fill in the `account_type` column for each account: `media` / `non-media` / `official`. Save the file.

```bash
python scripts/3_confirm.py      # confirmation check against media accounts
python scripts/4_analyze.py      # compute all metrics → output/
python scripts/5_figures.py      # generate 5 charts → output/figures/
python scripts/cover_image.py    # generate Ghost cover image → output/
```

**Outputs**

| File | Contents |
|---|---|
| `output/metrics.csv` | All computed metrics |
| `output/analysis_summary.txt` | Plain-text results summary |
| `output/top_claims.csv` | Top 20 clusters by engagement |
| `output/top_creators.csv` | Top 50 accounts by engagement |
| `output/figures/` | 5 PNG charts |

---

## Configuration

| File | Variable | Default | Effect |
|---|---|---|---|
| `scripts/1_cluster.py` | `SIMILARITY_THRESHOLD` | `0.72` | Cosine similarity cutoff for clustering |
| `scripts/2_classify.py` | `TOP_N` | `100` | Accounts exported for manual review |
| `scripts/3_confirm.py` | `CONFIRM_WINDOW_H` | `6` | Hours within which media confirmation counts |

---

## Data Collection

Posts were collected using [Apify's tweet-scraper](https://apify.com/quacker/twitter-scraper). Two queries were run combining ceasefire terms (وقف إطلاق النار, هدنة, خروقات) with South Lebanon location terms, then merged and deduplicated by post ID.

Engagement = likes + reposts + replies + quotes. Bookmarks and views excluded (inconsistent availability).

# Dataset Documentation — ReviewTrust Phase 1

## 1. Selected Dataset: Ott Deceptive Opinion Spam Corpus v1.4

- **Name:** Deceptive Opinion Spam Corpus v1.4 (`op_spam_v1.4.zip`)
- **Official Source:** [https://myleott.com/op_spam_v1.4.zip](https://myleott.com/op_spam_v1.4.zip)
- **Authors:** Myle Ott, Yejin Choi, Claire Cardie, Jeffrey T. Hancock (Cornell University)
- **Academic Citations:**
  - Ott, M., Choi, Y., Cardie, C., & Hancock, J. T. (2011). *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*. ACL 2011.
  - Ott, M., Cardie, C., & Hancock, J. T. (2013). *Negative Deceptive Opinion Spam*. NAACL-HLT 2013.
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)
- **Local Raw Archive:** `data/raw/op_spam_v1.4.zip` (1,172,634 bytes, SHA-256 `e3a61b3709ccaca842aeec7f525e273988cf3b1bab35151712cf89759a6724fa`)

## 2. Primary Dataset Assessment & Fallback Rationale

Two primary Yelp candidates were evaluated before selecting the Ott fallback:

1. **Stony Brook ODDS (`YelpChi` / `YelpNYC`):** The canonical academic landing page (`http://odds.cs.stonybrook.edu/yelpchi-dataset/`) returned `HTTP 403 Forbidden (Cloudflare error code 1034)` during automated verification and historically requires emailing the authors (`srayana@cs.stonybrook.edu`) for access to raw review text.
2. **Third-party GitHub mirrors (`darshandagly/Fake-Review-Detection`):** The repository's `df.csv` file contains aggressively preprocessed text (lowercased, punctuation stripped, stopwords removed), which destroys linguistic signals required in Task 3, while its raw `.db` link points to an unverified 936 MB Google Drive folder without clear redistribution licensing.

Per Task 2 guidelines, these issues were documented and the pipeline switched cleanly to the verified official Ott Deceptive Opinion Spam Corpus v1.4.

## 3. Schema, Size, and Class Distribution

- **Total raw records:** 1,600 `.txt` review files across 20 Chicago hotels (80 reviews per hotel).
- **Raw class balance:** 800 `deceptive` (`label=1`), 800 `truthful` (`label=0`).
- **Sentiment polarity balance:** 800 `positive` (400 deceptive, 400 truthful), 800 `negative` (400 deceptive, 400 truthful).
- **Missing values:** 0 missing values across all columns (`review_id`, `review_text`, `label`, `label_name`, `polarity`, `hotel_id`, `original_fold`, `source_platform`, `source_dir`, `source_path`).
- **Duplicate records:** 4 exact duplicate texts detected (all within `truthful` negative reviews of `affinia`, `monaco`, and `omni`).
  - `data/processed/ott_reviews_with_duplicates.csv` retains all 1,600 cleaned rows for future similarity analysis.
  - `data/processed/ott_reviews_clean.csv` deduplicates exact text matches to **1,596 unique reviews** (800 deceptive, 796 truthful) for supervised training and evaluation.

## 4. Available Metadata & Key Limitations

- **Available entity metadata:** `hotel_id` (20 distinct Chicago hotels). Used for grouped train/validation/test splitting (14 / 3 / 3 hotels) to prevent hotel-name leakage.
- **Unavailable metadata:** No `reviewer_id` and no `timestamp` exist in Ott v1.4; therefore reviewer-grouped splitting and chronological evaluation cannot be performed.
- **Controlled corpus caveat:** Positive truthful reviews come from TripAdvisor, negative truthful reviews come from Expedia/Hotels.com/Orbitz/Priceline/TripAdvisor/Yelp, and deceptive reviews were authored by Amazon Mechanical Turk (MTurk) crowdworkers under simulated deceptive prompts. Consequently:
  1. Model predictions reflect linguistic patterns distinguishing simulated MTurk deceptive reviews from real travel-site reviews in this 20-hotel corpus.
  2. High accuracy on Ott v1.4 does **not** guarantee equivalent performance on real-world e-commerce or Yelp filter-flagged fraud, nor does it establish fraud with certainty.

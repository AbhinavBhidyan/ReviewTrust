# ReviewTrust Phase 1 — Exploratory Data Analysis Report

## 1. Dataset Overview
- **Raw records:** 1600
- **Removed invalid/empty records:** 0
- **Exact duplicate records detected:** 4
- **Normalized-key duplicates detected:** 4
- **Records retained with duplicates (similarity archive):** 1600
- **Clean deduplicated records (supervised modeling):** 1596
- **Near-duplicate pairs (cosine >= 0.85) in clean set:** 0

## 2. Class Distribution (Clean Deduplicated Set)
- **deceptive:** 800
- **truthful:** 796

## 3. Review Length Statistics (Clean Set)
- **Word count:** min=25, median=127.5, mean=148.72, max=784
- **Character length:** min=149, median=698.0, mean=804.72, max=4158

### By Class
- **deceptive** (n=800): mean_words=146.64, median_words=125.0, mean_chars=790.6
- **truthful** (n=796): mean_words=150.81, median_words=130.0, mean_chars=818.91

## 4. Missing Values Summary
- Raw nulls across columns: `{'review_id': 0, 'review_text': 0, 'label': 0, 'label_name': 0, 'polarity': 0, 'hotel_id': 0, 'original_fold': 0, 'source_platform': 0, 'source_dir': 0, 'source_path': 0}`
- Clean nulls across columns: `{'review_id': 0, 'review_text': 0, 'label': 0, 'label_name': 0, 'polarity': 0, 'hotel_id': 0, 'original_fold': 0, 'source_platform': 0, 'source_dir': 0, 'source_path': 0, 'cleaned_text': 0, 'char_length': 0, 'word_count': 0, 'exclamation_count': 0, 'normalized_key': 0, 'is_exact_duplicate': 0, 'is_normalized_duplicate': 0}`

## 5. Visualizations
- `reports/figures/class_distribution.png`
- `reports/figures/review_length_distribution.png`
- `reports/figures/hotel_distribution.png`

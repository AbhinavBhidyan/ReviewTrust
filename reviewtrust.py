from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ==========================================================
# ReviewTrust - Product Review Trust Analysis Prototype v2
# ==========================================================

reviews = [
    "The battery lasts around 8 hours and the display quality is good.",
    "Amazing product!!! Best product ever!!! Must buy!!! Highly recommended!!!",
    "The camera is decent during the day but performs poorly at night.",
    "Excellent product, amazing quality, must buy, highly recommended!",
    "Excellent product, amazing quality, must buy, highly recommended!",
    "I have been using it for two months. Performance is good but the battery could be better."
]

promotional_phrases = [
    "must buy",
    "best product ever",
    "highly recommended",
    "amazing product",
    "excellent product"
]

positive_words = [
    "good", "excellent", "amazing",
    "best", "great", "recommended"
]

negative_words = [
    "bad", "poor", "poorly", "terrible",
    "worst", "disappointed"
]


def linguistic_analysis(review):

    text = review.lower()

    score = 0
    reasons = []

    # Promotional language
    promo_count = sum(
        phrase in text
        for phrase in promotional_phrases
    )

    if promo_count >= 2:
        score += 30
        reasons.append("High promotional language")

    # Excessive punctuation
    if review.count("!") >= 3:
        score += 20
        reasons.append("Excessive exclamation marks")

    # Generic / very short review
    words = re.findall(r"\b\w+\b", review)

    if len(words) < 7:
        score += 15
        reasons.append("Very short/generic review")

    # Extreme positive language
    positive = sum(word in text for word in positive_words)
    negative = sum(word in text for word in negative_words)

    if positive >= 4:
        score += 10
        reasons.append("Unusually strong positive sentiment")

    # Sentiment
    if positive > negative:
        sentiment = "Positive"
    elif negative > positive:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return score, sentiment, reasons


# ==========================================================
# STEP 1 - Linguistic Analysis
# ==========================================================

results = []

for review in reviews:

    score, sentiment, reasons = linguistic_analysis(review)

    results.append({
        "review": review,
        "score": score,
        "sentiment": sentiment,
        "reasons": reasons,
        "max_similarity": 0
    })


# ==========================================================
# STEP 2 - TF-IDF Similarity Analysis
# ==========================================================

vectorizer = TfidfVectorizer(stop_words="english")

matrix = vectorizer.fit_transform(reviews)

similarity_matrix = cosine_similarity(matrix)

similar_pairs = []

for i in range(len(reviews)):

    for j in range(i + 1, len(reviews)):

        similarity = similarity_matrix[i][j]

        results[i]["max_similarity"] = max(
            results[i]["max_similarity"],
            similarity
        )

        results[j]["max_similarity"] = max(
            results[j]["max_similarity"],
            similarity
        )

        if similarity >= 0.70:

            similar_pairs.append(
                (i, j, similarity)
            )


# ==========================================================
# STEP 3 - Add Similarity Risk
# ==========================================================

for result in results:

    similarity = result["max_similarity"]

    if similarity >= 0.90:

        result["score"] += 40
        result["reasons"].append(
            "Near-duplicate review detected"
        )

    elif similarity >= 0.70:

        result["score"] += 25
        result["reasons"].append(
            "High textual similarity detected"
        )

    result["score"] = min(
        result["score"],
        100
    )

    # Classification

    if result["score"] >= 50:

        result["classification"] = \
            "Potentially Suspicious"

    elif result["score"] >= 25:

        result["classification"] = \
            "Needs Review"

    else:

        result["classification"] = \
            "Likely Genuine"


# ==========================================================
# STEP 4 - Display Individual Analysis
# ==========================================================

print("\n" + "=" * 72)

print("                         REVIEWTRUST")

print("             Product Review Trust Analysis v2")

print("=" * 72)


for index, result in enumerate(results, 1):

    print(f"\nREVIEW {index}")
    print("-" * 72)

    print("Text:", result["review"])

    print(
        "Sentiment:",
        result["sentiment"]
    )

    print(
        "Suspicion Score:",
        f'{result["score"]}/100'
    )

    print(
        "Classification:",
        result["classification"]
    )

    print(
        "Maximum Similarity:",
        f'{result["max_similarity"] * 100:.1f}%'
    )

    if result["reasons"]:

        print(
            "Risk Indicators:",
            ", ".join(result["reasons"])
        )

    else:

        print(
            "Risk Indicators:",
            "No major suspicious patterns detected"
        )


# ==========================================================
# STEP 5 - Duplicate Detection Report
# ==========================================================

print("\n" + "=" * 72)

print("              DUPLICATE / COORDINATED REVIEW ANALYSIS")

print("=" * 72)


if similar_pairs:

    for i, j, similarity in similar_pairs:

        print(
            f"\nReview {i + 1} <-> Review {j + 1}"
        )

        print(
            f"Similarity: {similarity * 100:.1f}%"
        )

        print(
            "Risk: Potential repetitive or "
            "coordinated review pattern"
        )

else:

    print(
        "\nNo highly similar review pairs detected."
    )


# ==========================================================
# STEP 6 - Overall Trust Analysis
# ==========================================================

average_risk = sum(
    result["score"]
    for result in results
) / len(results)

trust_score = max(
    0,
    100 - average_risk
)

suspicious = sum(
    result["classification"]
    == "Potentially Suspicious"
    for result in results
)

needs_review = sum(
    result["classification"]
    == "Needs Review"
    for result in results
)

genuine = sum(
    result["classification"]
    == "Likely Genuine"
    for result in results
)


print("\n" + "=" * 72)

print("                    REVIEWTRUST REPORT")

print("=" * 72)

print(
    f"\nTotal Reviews Analyzed : {len(reviews)}"
)

print(
    f"Overall Trust Score    : {trust_score:.1f}/100"
)

print(
    f"Likely Genuine         : {genuine}"
)

print(
    f"Needs Review           : {needs_review}"
)

print(
    f"Potentially Suspicious : {suspicious}"
)


# ==========================================================
# STEP 7 - Explainable Trust Insight
# ==========================================================

print("\nAI-READY TRUST INSIGHT")
print("-" * 72)

if suspicious >= 2:

    insight = (
        "Multiple suspicious review patterns were detected. "
        "The analysis identified promotional language and "
        "high textual similarity between some reviews. "
        "These reviews should undergo additional verification."
    )

elif suspicious == 1:

    insight = (
        "Most reviews appear reasonably trustworthy, "
        "although one review contains significant suspicious "
        "patterns that may require additional verification."
    )

else:

    insight = (
        "The available reviews show relatively few suspicious "
        "patterns according to the current prototype."
    )

print(insight)


print("\n" + "=" * 72)

print(
    "Prototype Stage: NLP Trust Engine v2"
)

print(
    "Next Stage: LLM-based explanation and GenAI reasoning"
)

print("=" * 72)
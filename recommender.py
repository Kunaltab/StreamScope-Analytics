import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

def build_model(genres, summaries):
    combined = (pd.Series(genres).fillna("").astype(str) + " " +
                pd.Series(summaries).fillna("").astype(str)).tolist()
    if not any(text.strip() for text in combined):
        return None
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        return vectorizer.fit_transform(combined)
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            return None
        raise


def recommend(title, data, matrix, top_n=5):
    """Return distinct title recommendations, excluding the selected title."""
    if matrix is None or data.empty or top_n <= 0:
        return []
    matching = data.index[data["title"].eq(title)].tolist()
    if not matching:
        return []
    idx = matching[0]
    scores = linear_kernel(matrix[idx], matrix).ravel()
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    selected_normalized = str(title).strip().casefold()
    seen = {selected_normalized}
    results = []
    for i in ranked:
        candidate = data.at[i, "title"]
        if pd.isna(candidate):
            continue
        normalized = str(candidate).strip().casefold()
        if not normalized or normalized in seen or scores[i] <= 0:
            continue
        results.append((str(candidate), float(scores[i])))
        seen.add(normalized)
        if len(results) >= top_n:
            break
    return results



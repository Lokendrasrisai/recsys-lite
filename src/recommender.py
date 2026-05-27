
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def build_user_item_matrix(interactions):
    matrix = interactions.pivot_table(
        index="user_id",
        columns="item_id",
        values="engaged",
        aggfunc="mean",
        fill_value=0
    )
    return matrix

def collaborative_scores(matrix):
    similarity = cosine_similarity(matrix)
    sim_df = pd.DataFrame(similarity, index=matrix.index, columns=matrix.index)

    scores = {}
    for user in matrix.index:
        user_sim = sim_df[user].sort_values(ascending=False)[1:11]
        weighted = matrix.loc[user_sim.index].T.dot(user_sim.values)
        scores[user] = weighted.sort_values(ascending=False)
    return scores

def content_based_scores(users, items):
    scores = {}
    for _, u in users.iterrows():
        item_scores = items.copy()
        item_scores["score"] = (
            (item_scores["category"] == u["preferred_category"]).astype(float) * 0.5 +
            0.3 * item_scores["quality_score"] +
            0.2 * item_scores["popularity"]
        )
        scores[u["user_id"]] = item_scores.sort_values("score", ascending=False)
    return scores

def top_k_recommendations(user_id, collab_scores, content_scores, k=10):
    collab = collab_scores.get(user_id)
    content = content_scores.get(user_id)

    if collab is None:
        return content.head(k)[["item_id","category","score"]]

    collab_df = pd.DataFrame({
        "item_id": collab.index,
        "collab_score": collab.values
    })

    merged = content.merge(collab_df, on="item_id", how="left").fillna(0)
    merged["final_score"] = (
        0.6 * merged["collab_score"] +
        0.4 * merged["score"]
    )

    return merged.sort_values("final_score", ascending=False).head(k)

def recall_at_k(recommended_items, relevant_items, k=10):
    rec_k = set(recommended_items[:k])
    rel = set(relevant_items)
    if not rel:
        return 0
    return len(rec_k & rel) / len(rel)

def map_at_k(recommended_items, relevant_items, k=10):
    score = 0
    hits = 0
    relevant_items = set(relevant_items)

    for i, item in enumerate(recommended_items[:k], start=1):
        if item in relevant_items:
            hits += 1
            score += hits / i

    return score / max(len(relevant_items), 1)

def ndcg_at_k(recommended_items, relevant_items, k=10):
    relevant_items = set(relevant_items)
    dcg = 0

    for i, item in enumerate(recommended_items[:k], start=1):
        rel = 1 if item in relevant_items else 0
        dcg += rel / np.log2(i + 1)

    ideal_hits = min(len(relevant_items), k)
    idcg = sum([1 / np.log2(i + 1) for i in range(1, ideal_hits + 1)])

    return dcg / idcg if idcg > 0 else 0

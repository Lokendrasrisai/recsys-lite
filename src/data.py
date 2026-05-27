
import numpy as np
import pandas as pd

CATEGORIES = ["tech","fashion","sports","finance","gaming","travel"]

def generate_data(n_users=350, n_items=180, interactions=12000, seed=42):
    rng = np.random.default_rng(seed)

    users = pd.DataFrame({
        "user_id": [f"U{i:04d}" for i in range(n_users)],
        "preferred_category": rng.choice(CATEGORIES, n_users),
        "activity_score": rng.uniform(0.2, 1.0, n_users)
    })

    items = pd.DataFrame({
        "item_id": [f"I{i:04d}" for i in range(n_items)],
        "category": rng.choice(CATEGORIES, n_items),
        "quality_score": rng.uniform(0.2, 1.0, n_items),
        "popularity": rng.uniform(0.1, 1.0, n_items)
    })

    rows = []
    for _ in range(interactions):
        u = users.sample(1).iloc[0]
        i = items.sample(1).iloc[0]

        affinity = 0.45 if u["preferred_category"] == i["category"] else 0.08

        engagement_prob = min(
            0.92,
            0.10 +
            affinity +
            0.25 * u["activity_score"] +
            0.20 * i["quality_score"] +
            0.10 * i["popularity"]
        )

        engaged = rng.binomial(1, engagement_prob)

        rows.append({
            "user_id": u["user_id"],
            "item_id": i["item_id"],
            "category": i["category"],
            "engaged": engaged,
            "activity_score": u["activity_score"],
            "quality_score": i["quality_score"],
            "popularity": i["popularity"]
        })

    interactions_df = pd.DataFrame(rows)
    return users, items, interactions_df

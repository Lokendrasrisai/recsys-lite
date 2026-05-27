
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px

from src.data import generate_data
from src.recommender import (
    build_user_item_matrix,
    collaborative_scores,
    content_based_scores,
    top_k_recommendations,
    recall_at_k,
    map_at_k,
    ndcg_at_k
)

st.set_page_config(page_title="RecSys Lite", layout="wide")

st.markdown('''
<style>
.block-container {padding-top:1.2rem; max-width:1350px;}
.hero {
padding:1.4rem 1.6rem;
border-radius:28px;
background: linear-gradient(135deg, rgba(15,23,42,0.98), rgba(219,39,119,0.82), rgba(59,130,246,0.82));
margin-bottom:1rem;
}
.hero h1 {color:white; margin:0; font-size:2.5rem;}
.hero p {color:#e2e8f0;}
</style>

<div class="hero">
<h1>RecSys Lite</h1>
<p>User engagement recommendation system with collaborative filtering and content-based ranking.</p>
</div>
''', unsafe_allow_html=True)

with st.spinner("Generating interaction data and recommendation models..."):
    users, items, interactions = generate_data()
    matrix = build_user_item_matrix(interactions)
    collab = collaborative_scores(matrix)
    content = content_based_scores(users, items)

user_id = st.selectbox("Select User", users["user_id"].tolist())

recs = top_k_recommendations(user_id, collab, content, k=10)

relevant_items = interactions[
    (interactions["user_id"] == user_id) &
    (interactions["engaged"] == 1)
]["item_id"].unique().tolist()

recommended_items = recs["item_id"].tolist()

recall = recall_at_k(recommended_items, relevant_items, 10)
mapk = map_at_k(recommended_items, relevant_items, 10)
ndcg = ndcg_at_k(recommended_items, relevant_items, 10)

m1,m2,m3,m4 = st.columns(4)
m1.metric("Users", len(users))
m2.metric("Items", len(items))
m3.metric("Recall@10", f"{recall:.3f}")
m4.metric("NDCG@10", f"{ndcg:.3f}")

tab1, tab2, tab3 = st.tabs(["Top Recommendations","Engagement Analytics","Evaluation"])

with tab1:
    st.dataframe(
        recs[["item_id","category","quality_score","popularity","final_score"]],
        use_container_width=True,
        hide_index=True
    )

with tab2:
    fig = px.histogram(
        interactions,
        x="category",
        color="engaged",
        title="Engagement by Category"
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.scatter(
        recs,
        x="quality_score",
        y="final_score",
        color="category",
        size="popularity",
        title="Recommendation Score vs Quality"
    )
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.write("### Recommendation Metrics")
    st.code(f'''
Recall@10 = {recall:.3f}
MAP@10 = {mapk:.3f}
NDCG@10 = {ndcg:.3f}
''')

    st.info("RecSys Lite combines collaborative filtering with content-based features to simulate engagement prediction and Top-K recommendation ranking.")

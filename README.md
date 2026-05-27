# RecSys Lite

Recommendation system for user-item engagement prediction and Top-K recommendations.

## Features
- synthetic user-item interaction dataset
- collaborative filtering baseline
- content-based recommendation features
- engagement prediction
- top-K recommendations
- cold-start handling
- Recall@K evaluation
- MAP@K evaluation
- NDCG@K evaluation
- Streamlit recommendation dashboard

## Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Portfolio Positioning
Built a recommendation system that models user-item interactions to predict engagement and generate Top-K recommendations, comparing collaborative filtering and feature-based ML approaches using Recall@K, MAP@K, and NDCG@K evaluation.

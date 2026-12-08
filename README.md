# Retail Market Basket & Cross-Sell Recommendation Engine

A B.Tech 2nd Year Machine Learning mini-project that discovers product associations from retail transaction logs using the **FP-Growth** algorithm and serves real-time cross-sell suggestions via **Streamlit**.

## Features
- **Frequent Itemset Mining:** Uses `mlxtend` FP-Growth to extract high-frequency product bundles.
- **Association Rule Filtering:** Ranks recommendations using **Support**, **Confidence**, and **Lift (> 1.0)**.
- **Interactive Cart UI:** Live web dashboard to test cross-sell recommendations.

## Quick Start
```bash
git clone https://github.com<your-username>/retail-market-basket-recommender.git
cd retail-market-basket-recommender
pip install -r requirements.txt
streamlit run app.py
```

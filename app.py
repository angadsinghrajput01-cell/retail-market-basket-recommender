import streamlit as st
from src.recommender import MarketBasketRecommender

st.set_page_config(page_title="Retail Cross-Sell Engine", layout="centered")
st.title("Retail Market Basket & Cross-Sell Engine")
st.write("Select items in a customer's cart to see real-time cross-sell recommendations powered by FP-Growth.")

# Sample retail transaction logs
SAMPLE_TRANSACTIONS = [
    ["Whole Milk", "Bread", "Butter", "Eggs"],
    ["Whole Milk", "Bread", "Butter"],
    ["Bread", "Butter", "Jam"],
    ["Whole Milk", "Cereal", "Banana"],
    ["Pasta", "Pasta Sauce", "Olive Oil", "Parmesan Cheese"],
    ["Pasta", "Pasta Sauce", "Garlic Bread"],
    ["Pasta", "Pasta Sauce", "Olive Oil"],
    ["Coffee Beans", "Paper Filters", "Whole Milk", "Sugar"],
    ["Coffee Beans", "Paper Filters", "Mug"],
    ["Smartphone", "Screen Guard", "Phone Case", "Charger"],
    ["Smartphone", "Screen Guard", "Phone Case"],
    ["Laptop", "Wireless Mouse", "Laptop Sleeve", "USB-C Hub"],
    ["Laptop", "Wireless Mouse", "Laptop Sleeve"],
    ["Whole Milk", "Bread", "Eggs", "Cheese"],
    ["Bread", "Butter", "Eggs"]
]

@st.cache_resource
def load_model():
    model = MarketBasketRecommender(min_support=0.1, min_confidence=0.4)
    model.fit(SAMPLE_TRANSACTIONS)
    return model

model = load_model()
all_items = sorted({item for basket in SAMPLE_TRANSACTIONS for item in basket})

selected_cart = st.multiselect("Customer Shopping Cart:", options=all_items, default=["Pasta"])

if selected_cart:
    recs = model.recommend(selected_cart, top_n=4)
    st.subheader("Recommended Cross-Sell Items")
    if recs:
        for r in recs:
            st.success(f"**{r['product']}** — {r['confidence']}% Confidence | {r['lift']}x Lift *(Triggered by: {r['based_on']})*")
    else:
        st.info("No strong cross-sell associations found for this combination.")

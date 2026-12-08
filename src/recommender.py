import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

class MarketBasketRecommender:
    def __init__(self, min_support=0.05, min_confidence=0.3):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.rules = pd.DataFrame()

    def fit(self, transactions: list[list[str]]):
        """Trains the FP-Growth association rule model on transaction lists."""
        te = TransactionEncoder()
        te_ary = te.fit(transactions).transform(transactions)
        df = pd.DataFrame(te_ary, columns=te.columns_)

        frequent_itemsets = fpgrowth(df, min_support=self.min_support, use_colnames=True)
        if frequent_itemsets.empty:
            return self

        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=self.min_confidence)
        # Keep rules with positive correlation (Lift > 1)
        self.rules = rules[rules["lift"] > 1.0].sort_values(by=["lift", "confidence"], ascending=False)
        return self

    def recommend(self, cart_items: list[str], top_n: int = 3) -> list[dict]:
        """Returns top cross-sell product recommendations for items currently in cart."""
        if self.rules.empty or not cart_items:
            return []

        cart_set = set(cart_items)
        recommendations = {}

        for _, row in self.rules.iterrows():
            antecedents = set(row["antecedents"])
            consequents = set(row["consequents"])

            if antecedents.issubset(cart_set):
                for item in consequents - cart_set:
                    if item not in recommendations or row["lift"] > recommendations[item]["lift"]:
                        recommendations[item] = {
                            "product": item,
                            "confidence": round(row["confidence"] * 100, 1),
                            "lift": round(row["lift"], 2),
                            "based_on": ", ".join(antecedents)
                        }

        sorted_recs = sorted(recommendations.values(), key=lambda x: (x["lift"], x["confidence"]), reverse=True)
        return sorted_recs[:top_n]

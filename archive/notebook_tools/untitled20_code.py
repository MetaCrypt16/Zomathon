# --- Cell 0 ---
import pandas as pd
import numpy as np

# Load
orders_train = pd.read_csv(r"D:\Zomathon\orders_sg_train.txt")
vendors      = pd.read_csv(r"D:\Zomathon\vendors_sg.txt")
products     = pd.read_csv(r"D:\Zomathon\products_sg.txt")

# Merge
train = (
    orders_train
    .merge(vendors, on="vendor_id", how="left")
    .merge(products, on="product_id", how="left")
)

# --- Cell 1 ---
train = train.loc[:, ~train.columns.str.contains("^Unnamed")]

train["chain_id"] = train["chain_id"].fillna("Independent")


train["order_time"] = pd.to_datetime(train["order_time"])


# --- Cell 2 ---
train = train.rename(columns={"vendor_id_x": "vendor_id", "geohash_y": "geohash"})


# --- Cell 3 ---
train = train.sort_values(["customer_id","order_time"])

baskets = (
    train.groupby(["customer_id","order_id"])
    .agg({
        "product_id": list,
        "vendor_id": "first",
        "order_time": "first"
    })
    .reset_index()
)

# --- Cell 4 ---
vendor_products = (
    train.groupby("vendor_id")["product_id"]
    .unique()
    .to_dict()
)

# --- Cell 5 ---
cart_states = []

for _, row in baskets.iterrows():
    items = row["product_id"]
    vendor = row["vendor_id"]
    customer = row["customer_id"]
    order_time = row["order_time"]

    if len(items) < 2:
        continue

    for i in range(1, len(items)):
        current_cart = items[:i]
        next_item = items[i]

        cart_states.append({
            "customer_id": customer,
            "vendor_id": vendor,
            "cart_items": current_cart,
            "target_item": next_item,
            "order"
        })

cart_df = pd.DataFrame(cart_states)

# --- Cell 6 ---
import random

training_rows = []

for _, row in cart_df.iterrows():

    vendor = row["vendor_id"]
    cart = row["cart_items"]
    positive = row["target_item"]

    # Candidate pool
    candidates = set(vendor_products.get(vendor, []))
    candidates = candidates - set(cart)

    # Add positive sample
    training_rows.append({
        "customer_id": row["customer_id"],
        "vendor_id": vendor,
        "cart_size": len(cart),
        "candidate_item": positive,
        "label": 1,
        "order_time" : row["order_time"]
    })

    # Remove positive from negative pool
    negative_pool = list(candidates - {positive})

    # Only sample if pool not empty
    if len(negative_pool) > 0:
        num_negatives = min(5, len(negative_pool))
        negatives = random.sample(negative_pool, num_negatives)

        for neg in negatives:
            training_rows.append({
                "customer_id": row["customer_id"],
                "vendor_id": vendor,
                "cart_size": len(cart),
                "candidate_item": neg,
                "label": 0,
                "order_time" : row["order_time"]
            })

train_model_df = pd.DataFrame(training_rows)

# --- Cell 7 ---
# Product popularity
product_pop = train["product_id"].value_counts().to_dict()

train_model_df["product_popularity"] = train_model_df["candidate_item"].map(product_pop)

# Vendor-product popularity
vendor_product_pop = (
    train.groupby(["vendor_id","product_id"])
    .size()
    .to_dict()
)

train_model_df["vendor_product_pop"] = train_model_df.apply(
    lambda x: vendor_product_pop.get((x["vendor_id"], x["candidate_item"]),0),
    axis=1
)

# User order count
user_orders = train.groupby("customer_id")["order_id"].nunique().to_dict()

train_model_df["user_order_count"] = train_model_df["customer_id"].map(user_orders)

train_model_df.fillna(0, inplace=True)

# --- Cell 8 ---
train_model_df.info()

# --- Cell 9 ---
train_model_df["query_id"] = (
    train_model_df["customer_id"].astype(str) + "_" +
    train_model_df["vendor_id"].astype(str) + "_" +
    train_model_df["cart_size"].astype(str)
)

# --- Cell 10 ---
from sklearn.model_selection import train_test_split

# Get unique cart states
unique_queries = train_model_df["query_id"].unique()

# 80-20 split on queries
train_queries, test_queries = train_test_split(
    unique_queries,
    test_size=0.2,
    random_state=42
)

# Create splits
train_df = train_model_df[
    train_model_df["query_id"].isin(train_queries)
].copy()

test_df = train_model_df[
    train_model_df["query_id"].isin(test_queries)
].copy()

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

# --- Cell 11 ---
features = [
    "cart_size",
    "product_popularity",
    "vendor_product_pop",
    "user_order_count"
]

X_train = train_df[features]
y_train = train_df["label"]

X_test = test_df[features]
y_test = test_df["label"]

# --- Cell 12 ---
import lightgbm as lgb

train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_test, label=y_test)

params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1
}

model = lgb.train(
    params,
    train_data,
    valid_sets=[val_data],
    num_boost_round=500
)

# --- Cell 13 ---
test_df["pred_score"] = model.predict(X_test)

# --- Cell 14 ---
from sklearn.metrics import roc_auc_score
import numpy as np

# AUC
auc = roc_auc_score(test_df["label"], test_df["pred_score"])


def precision_at_k_grouped(df, k=10):
    scores = []
    for _, group in df.groupby("query_id"):
        group = group.sort_values("pred_score", ascending=False)
        top_k = group.head(k)
        scores.append(top_k["label"].sum() / k)
    return np.mean(scores)


def recall_at_k_grouped(df, k=10):
    scores = []
    for _, group in df.groupby("query_id"):
        group = group.sort_values("pred_score", ascending=False)
        top_k = group.head(k)
        scores.append(top_k["label"].sum() / group["label"].sum())
    return np.mean(scores)


def ndcg_at_k_grouped(df, k=10):
    ndcgs = []
    for _, group in df.groupby("query_id"):
        group = group.sort_values("pred_score", ascending=False)

        gains = group["label"].values[:k]
        discounts = 1 / np.log2(np.arange(2, len(gains) + 2))
        dcg = np.sum(gains * discounts)

        ideal_gains = sorted(group["label"], reverse=True)[:k]
        ideal_discounts = 1 / np.log2(np.arange(2, len(ideal_gains) + 2))
        idcg = np.sum(np.array(ideal_gains) * ideal_discounts)

        if idcg > 0:
            ndcgs.append(dcg / idcg)

    return np.mean(ndcgs)

# --- Cell 15 ---


# --- Cell 16 ---
print("AUC:", auc)
print("Precision@10:", precision_at_k_grouped(test_df, 10))
print("Recall@10:", recall_at_k_grouped(test_df, 10))
print("NDCG@10:", ndcg_at_k_grouped(test_df, 10))

# --- Cell 17 ---
train_interactions = train_df[train_df["label"] == 1][
    ["customer_id", "candidate_item"]
].copy()

test_interactions = test_df[test_df["label"] == 1][
    ["customer_id", "candidate_item"]
].copy()

# --- Cell 18 ---
from sklearn.preprocessing import LabelEncoder

user_encoder = LabelEncoder()
item_encoder = LabelEncoder()

user_encoder.fit(train_interactions["customer_id"])
item_encoder.fit(train_interactions["candidate_item"])

# --- Cell 19 ---
test_df = test_df[
    test_df["customer_id"].isin(user_encoder.classes_) &
    test_df["candidate_item"].isin(item_encoder.classes_)
].copy()

# --- Cell 20 ---
train_interactions["user_id"] = user_encoder.transform(
    train_interactions["customer_id"]
)

train_interactions["item_id"] = item_encoder.transform(
    train_interactions["candidate_item"]
)

# --- Cell 21 ---
import numpy as np
import scipy.sparse as sp

user_item_matrix = sp.coo_matrix(
    (np.ones(len(train_interactions)),
     (train_interactions["user_id"],
      train_interactions["item_id"]))
).tocsr()

# --- Cell 22 ---
pip install implicit


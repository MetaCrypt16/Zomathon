pip install pandas openpyxl numpy

import pandas as pd
import numpy as np


import pandas as pd

# =============================
# 1️⃣ READ FILES (already done by you)
# =============================

# Train
df_orders_tw_train = pd.read_csv(r"D:\Zomathon\orders_sg_train.txt")
df_vendors_tw = pd.read_csv(r"D:\Zomathon\vendors_sg.txt")
df_products_tw = pd.read_csv(r"D:\Zomathon\products_sg.txt")

# Test
df_orders_tw_test = pd.read_csv(r"D:\Zomathon\orders_sg_test.txt")

# =============================
# 2️⃣ MERGE FOR TRAIN
# =============================

df_train_merged = (
    df_orders_tw_train
    .merge(df_vendors_tw, on="vendor_id", how="left")
    .merge(df_products_tw, on="product_id", how="left")
)

print("Train merged shape:", df_train_merged.shape)

# =============================
# 3️⃣ MERGE FOR TEST
# =============================

df_test_merged = (
    df_orders_tw_test
    .merge(df_vendors_tw, on="vendor_id", how="left")
    .merge(df_products_tw, on="product_id", how="left")
)

print("Test merged shape:", df_test_merged.shape)

df_train_merged.info()

df_train_merged["primary_cuisine"].unique()

df_train_merged.shape

# Count how many times each customer appears
customer_counts = df_train_merged["customer_id"].value_counts()

# Keep only customers appearing more than once
df_filtered = df_train_merged[
    df_train_merged["customer_id"].isin(
        customer_counts[customer_counts > 1].index
    )
]

print("Original shape:", df_train_merged.shape)
print("Filtered shape:", df_filtered.shape)

df_train_merged["order_id"].nunique()

df_train = df_train_merged

df_train.columns

df_train.head

df_train = df_train.loc[:, ~df_train.columns.str.contains('^Unnamed')]

df_test = df_test_merged

df_test = df_test.loc[:, ~df_test.columns.str.contains('^Unnamed')]

df_train.columns

(df_train["vendor_id_x"] != df_train["vendor_id_y"]).sum()

(df_train["vendor_id_x"] != df_train["vendor_id_y"]).sum()

df_train.drop(columns=["vendor_id_y", "geohash_x"], inplace=True)

df_test.drop(columns=["vendor_id_y", "geohash_x"], inplace=True)

df_train = df_train.rename(columns={"vendor_id_x": "vendor_id", "geohash_y": "geohash"})

df_test = df_test.rename(columns={"vendor_id_x": "vendor_id", "geohash_y": "geohash"})

df_train.iloc[[0]]

df_train["unit_price"].describe()

(df_train["unit_price"] == 0).sum()

df_train.isnull().sum()

df_train["chain_id"] = df_train["chain_id"].fillna("Independent")

df_test["chain_id"] = df_test["chain_id"].fillna("Independent")

df_train.isnull().sum()

df_train.info()

df_train["primary_cuisine"] = df_train["primary_cuisine"].astype("category")
df_train["primary_cuisine"].dtype

df_train.shape

df_train["chain_id"].nunique()

df_train["product_id"].nunique()

df_train["product_id"] = df_train["product_id"].astype("category")

df_train.info()

df_train = df_train.sort_values(["customer_id", "order_day", "order_id"])

orders = (
    df_train
    .sort_values(["customer_id", "order_day", "order_id"])
    .groupby("order_id")["product_id"]
    .apply(list)
)

print(orders.iloc[[1345]])

print(orders.iloc[0])

orders.shape

for i in range(0,5):
    print("Order:", orders.index[i])
    print("Items:", orders.iloc[i])
    print("-" * 30)

type(orders.iloc[0])

user_order_freq = (
    df_train.groupby("customer_id")["order_id"]
    .nunique()
    .rename("user_order_count")
)

df_train = df_train.merge(user_order_freq, on="customer_id", how="left")

df_test = df_test.merge(user_order_freq, on="customer_id", how="left")

last_order_day = (
    df_train.groupby("customer_id")["order_day"]
    .max()
    .rename("last_order_day")
)

df_train = df_train.merge(
    last_order_day,
    on="customer_id",
    how="left"
)

# 1. First, strip " days" from the text and convert it to floats
df_train["order_day"] = df_train["order_day"].str.replace(" days", "", regex=False).astype(float)

# 2. Rebuild the order_level dataframe
order_level = (
    df_train[["customer_id", "order_id", "order_day"]]
    .drop_duplicates()
    .sort_values(["customer_id", "order_day"])
)

# 3. Calculate prev_order_day
order_level["prev_order_day"] = (
    order_level.groupby("customer_id")["order_day"]
    .shift(1)
)

# 4. Now the math will work correctly!
order_level["user_recency"] = (
    order_level["order_day"] - order_level["prev_order_day"]
)

order_level["user_recency"] = order_level["user_recency"].fillna(-1)

# 5. Merge back to train
df_train = df_train.merge(
    order_level[["order_id", "user_recency"]],
    on="order_id",
    how="left"
)


# View a random sample of rows with the new column
display(df_train[["customer_id", "order_id", "order_day", "user_recency"]].head(10))


pip install seaborn matplotlib


import matplotlib.pyplot as plt
import seaborn as sns

# Calculate the length of the list of products for every single order
cart_sizes = orders.apply(len)

print("Basket / Cart Size Statistics:")
print(cart_sizes.describe())

# Plot the distribution of Cart Sizes
plt.figure(figsize=(10, 5))
sns.histplot(cart_sizes, bins=range(1, int(cart_sizes.max()) + 2), kde=False, color='#FF5A5F')
plt.title('Distribution of Cart Sizes', fontsize=16)
plt.xlabel('Number of Items in Cart', fontsize=12)
plt.ylabel('Number of Orders', fontsize=12)
plt.xlim(0, 15)  # Truncate to 15 to make it readable, outliers will exist
plt.show()


# Explode the lists back out into individual rows just to count frequencies globally
exploded_items = orders.explode()

item_counts = exploded_items.value_counts()

print("Top 10 Most Frequently Ordered Items (Product IDs):")
print(item_counts.head(10))

# To get the names of the items instead of just their ID, map it back to df_train
item_names_dict = df_train[['product_id', 'name']].drop_duplicates().set_index('product_id')['name'].to_dict()

# Plot Top 20 Most Frequently Ordered Item Names
top_20_ids = item_counts.head(20)
top_20_names = [str(item_names_dict.get(pid, pid)) for pid in top_20_ids.index]

plt.figure(figsize=(12, 6))
sns.barplot(x=top_20_ids.values, y=top_20_names, palette='viridis')
plt.title('Top 20 Most Ordered Items across all Carts')
plt.xlabel('Total Orders')
plt.ylabel('Item Name')
plt.show()


from collections import Counter
from itertools import combinations
import pandas as pd

# Generate pairs of items that appear in the SAME order
# This counts how many times (Item A, Item B) appear in an order together.
pair_counter = Counter()

# Note: We iterate over the lists of products in 'orders'
for item_list in orders:
    # We sort to ensure (A, B) is counted same as (B, A)
    # But only evaluate carts that have at least 2 items
    if len(item_list) > 1:
        # Get all 2-item combinations in this cart
        pairs = combinations(sorted(set(item_list)), 2)
        pair_counter.update(pairs)

# Convert to DataFrame for easy viewing
top_pairs = pair_counter.most_common(20)

pair_df = pd.DataFrame(top_pairs, columns=['Item_Pair_IDs', 'Frequency'])

# Map the IDs back to names
pair_df['Item_1_Name'] = pair_df['Item_Pair_IDs'].apply(lambda x: item_names_dict.get(x[0], x[0]))
pair_df['Item_2_Name'] = pair_df['Item_Pair_IDs'].apply(lambda x: item_names_dict.get(x[1], x[1]))

print("Top 20 Most Frequent Item Pairs Brought Together:")
display(pair_df[['Item_1_Name', 'Item_2_Name', 'Frequency']])



import pandas as pd

# ==========================================
# 1. See How Many Unique Orders There Are
# ==========================================
total_unique_orders = len(orders)
print(f"Total Unique Orders (Carts) in Train Set: {total_unique_orders:,}")
print("-" * 50)


# ==========================================
# 2. View the Raw Cart Data (Order ID -> List of Products)
# ==========================================
print("Here is a raw look at the first 5 carts created:")
display(orders.head())
print("-" * 50)


# ==========================================
# 3. View the Human-Readable Carts (with Item Names)
# ==========================================
# Let's map those cryptic product IDs back to actual human-readable names so you can see what the meal was!
item_names_dict = df_train[['product_id', 'name']].drop_duplicates().set_index('product_id')['name'].to_dict()

# Print out 5 random carts to inspect what people are eating together
import random

# Get 5 random order IDs
sample_order_ids = random.sample(list(orders.index), 5)

for order_id in sample_order_ids:
    product_list = orders[order_id]
    
    # Translate the product IDs to Names
    named_cart = [str(item_names_dict.get(pid, pid)) for pid in product_list]
    
    print(f"\nOrder ID: {order_id}")
    print(f"Number of Items: {len(named_cart)}")
    print(f"Cart Contents: {named_cart}")


pip install plotly


import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# 1. Calculate Unique Users and Order Frequency
unique_users_count = df_train['customer_id'].nunique()
print(f"Total Number of Unique Users: {unique_users_count:,}")

# Find out how many orders each user made
user_order_counts = df_train.groupby('customer_id')['order_id'].nunique()

# Put it into a dataframe for Plotly
user_freq_df = user_order_counts.value_counts().reset_index()
user_freq_df.columns = ['Total_Orders_Made', 'Number_of_Users']

# For a cleaner graph, let's group all users who made more than 15 orders into "15+"
max_orders_to_show = 15
user_freq_df['Order_Bucket'] = user_freq_df['Total_Orders_Made'].apply(
    lambda x: str(x) if x <= max_orders_to_show else f"{max_orders_to_show}+"
)
grouped_freq = user_freq_df.groupby('Order_Bucket', as_index=False)['Number_of_Users'].sum()

# Sort the buckets numerically
grouped_freq['Sort_Key'] = grouped_freq['Order_Bucket'].apply(
    lambda x: int(x.replace('+', '')) if '+' in x else int(x)
)
grouped_freq = grouped_freq.sort_values('Sort_Key')

# 2. Plotting with Plotly (Red & Black Theme)
fig = px.bar(
    grouped_freq, 
    x='Order_Bucket', 
    y='Number_of_Users',
    text='Number_of_Users',
    title=f"User Order Frequency Distribution (Total Users: {unique_users_count:,})",
    labels={'Order_Bucket': 'Total Orders Placed by a User', 'Number_of_Users': 'Number of Users'}
)

# Apply the strict Red and Black Theme
fig.update_traces(
    marker_color='#FF0000',  # Bright Red bars
    textposition='outside',
    textfont=dict(color='white')
)

fig.update_layout(
    plot_bgcolor='#111111',  # Deep black/grey background for the plot area
    paper_bgcolor='#000000', # Pure black for the surrounding paper
    font=dict(color='white'),   # White text so it shows up on black
    title_font_size=20,
    title_x=0.5,             # Center the title
    xaxis=dict(
        showgrid=False,
        zeroline=False,
        linecolor='#333333'
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor='#333333',     # Dark grey grid lines
        zeroline=False
    )
)

fig.show()


import pandas as pd
import plotly.express as px

# 1. Convert order_time to an actual datetime object to extract the hour
# Note: if df_train['order_time'] is already a datetime.time object, the first line will throw an error.
# If so, you can just do: df_train['hour'] = df_train['order_time'].apply(lambda x: x.hour)
try:
    df_train['order_time'] = pd.to_datetime(df_train['order_time'], format='%H:%M:%S').dt.time
    df_train['hour'] = pd.to_datetime(df_train['order_time'].astype(str), format='%H:%M:%S').dt.hour
except Exception:
    df_train['hour'] = df_train['order_time'].apply(lambda x: x.hour)

# 2. Group by hour to see activity
hourly_orders = df_train.groupby('hour', as_index=False)['order_id'].nunique()
hourly_orders.columns = ['Hour_of_Day', 'Total_Orders']

# 3. Create 'Meal Time' buckets (Feature Engineering)
def determine_meal_time(hour):
    if 6 <= hour < 11: return 'Breakfast'
    elif 11 <= hour < 15: return 'Lunch'
    elif 15 <= hour < 18: return 'Snack'
    elif 18 <= hour < 22: return 'Dinner'
    else: return 'Late Night'

df_train['meal_time'] = df_train['hour'].apply(determine_meal_time)

# 4. Plotly Graph: Distribution of Orders by Hour of Day (Red & Black Theme)
fig = px.bar(
    hourly_orders, 
    x='Hour_of_Day', 
    y='Total_Orders',
    text='Total_Orders',
    title="Distribution of Orders by Hour of Day",
    labels={'Hour_of_Day': 'Hour of Day (0-23)', 'Total_Orders': 'Total Unique Orders'}
)

# Apply the strict Red and Black Theme
fig.update_traces(
    marker_color='#FF0000',  # Bright Red bars
    textposition='outside',
    textfont=dict(color='white')
)

fig.update_layout(
    plot_bgcolor='#111111',  # Deep black/grey background for the plot area
    paper_bgcolor='#000000', # Pure black for the surrounding paper
    font=dict(color='white'),   # White text
    title_font_size=20,
    title_x=0.5,             # Center the title
    xaxis=dict(
        tickmode='linear',       # Force it to show every single hour (0, 1, 2... 23)
        tick0=0,
        dtick=1,
        showgrid=False,
        zeroline=False,
        linecolor='#333333'
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor='#333333',     # Dark grey grid lines
        zeroline=False
    )
)

fig.show()

# 5. Print Meal Distribution Status
print("\nDistribution of Orders by Meal Time:")
print(df_train.groupby('meal_time')['order_id'].nunique().sort_values(ascending=False))


import pandas as pd

# Load the raw products file independently
df_products_raw = pd.read_csv("D:\\Zomathon\\products_sg.txt")

# Sort by unit_price descending so you can see the most expensive items at the top
df_products_sorted = df_products_raw.sort_values(by='unit_price', ascending=False)

print("Top 10 Most Expensive Items:")
display(df_products_sorted.head(10))

print("\nTop 10 Cheapest Items (that cost > 0):")
# Filter out free items (like zero-cost sauce packets) to see true cheap items
display(df_products_sorted[df_products_sorted['unit_price'] > 0].tail(10))

print("\nOverall Price Statistics for 'unit_price':")
print(df_products_raw['unit_price'].describe())


User Segmentation (RFM Analysis Primer){Lack of personalization based on individual user preferences... User segments (budget, premium, frequent).}

# Create user_profiles which was missing
# We assume df_train has customer_id and order_id
user_profiles = df_train.groupby('customer_id').agg(
    total_orders=('order_id', 'nunique')
).reset_index()
print(f"Created user_profiles with {len(user_profiles)} users.")


# Analyze how many orders a typical user has placed
order_counts_per_user = user_profiles['total_orders']

print(f"Percentage of Users with only 1 order (Extreme Cold Start):")
one_order_users = (order_counts_per_user == 1).sum()
print(f"{one_order_users} users ({one_order_users / len(order_counts_per_user) * 100:.2f}%)")

plt.figure(figsize=(8, 4))
sns.histplot(order_counts_per_user[order_counts_per_user <= 10], bins=10, discrete=True)
plt.title('Number of Orders Per User (capped at 10)')
plt.xlabel('Total Lifetime Orders')
plt.ylabel('Number of Users')
plt.show()


pip install tqdm


display(df_ml_training.iloc[:30:])

import pandas as pd

print("Fixing missing temporal columns...")

# 1. Convert the 'order_time' text into actual pandas Datetime format
# Your time data looks like "19:03:03"
df_train['order_time'] = pd.to_datetime(df_train['order_time'], format='%H:%M:%S', errors='coerce').dt.time

# 2. Extract strictly the 'hour' (e.g., 19:03:03 becomes just 19)
df_train['hour'] = pd.to_datetime(df_train['order_time'].astype(str), format='%H:%M:%S', errors='coerce').dt.hour

# 3. Create a logic rule for 'meal_time'
def determine_meal_time(hour):
    if pd.isna(hour):
        return 'Unknown'
    if 5 <= hour < 11:
        return 'Breakfast'
    elif 11 <= hour < 14:
        return 'Lunch'
    elif 14 <= hour < 18:
        return 'Snack/Afternoon'
    elif 18 <= hour < 22:
        return 'Dinner'
    else:
        return 'Late Night'

# 4. Apply the rule to create the 'meal_time' column!
df_train['meal_time'] = df_train['hour'].apply(determine_meal_time)

print("Columns added successfully! Let's check them:")
display(df_train[['order_time', 'hour', 'meal_time']].head())




pip install xgboost scikit-learn


vendor_item_pop = (
    df_train
    .groupby(["vendor_id", "product_id"])
    .size()
    .reset_index(name="count")
)

vendor_item_pop = vendor_item_pop.sort_values(
    ["vendor_id", "count"],
    ascending=[True, False]
)

vendor_top_items = (
    vendor_item_pop
    .groupby("vendor_id")["product_id"]
    .apply(list)
    .to_dict()
)

vendor_top_items[vendor_id]

def recommend_vendor_top_n(vendor_id, cart_items=None, N=10):
    if cart_items is None:
        cart_items = set()
    
    ranked_items = vendor_top_items.get(vendor_id, [])
    
    filtered = [
        item for item in ranked_items
        if item not in cart_items
    ]
    
    return filtered[:N]

predictions = {}

for _, row in df_test.iterrows():
    
    vendor = row["vendor_id"]
    
    # if you have cart items stored as list
    cart = row.get("cart_items", [])
    
    pred = recommend_vendor_top_n(vendor, cart, N=10)
    
    predictions[row["order_id"]] = pred

# Phase 3 & 4: TIFU-KNN Data Structuring & Implementation
import collections
import math
from tqdm import tqdm
import numpy as np

print("Structuring Data for TIFU-KNN...")

# 1. Group by order_id to get baskets
# Optimization: if product_id is already a list, we might not need to aggregate, but let's assume it's flat lines.
if 'product_id' in df_train.columns and not isinstance(df_train['product_id'].iloc[0], list):
    
    # Handle possible unhashable types before aggregations by only grouping necessary columns
    baskets = df_train[['order_id', 'customer_id', 'product_id', 'order_day']].groupby('order_id').agg({
        'customer_id': 'first',
        'product_id': list,
        'order_day': 'first' # Ensure chronological ordering
    }).reset_index()
else:
    # If using 'orders' series generated in EDA
    baskets = df_train[['order_id', 'customer_id', 'order_day']].drop_duplicates()
    basket_items = df_train.groupby('order_id')['product_id'].apply(list).reset_index()
    baskets = baskets.merge(basket_items, on='order_id', how='left')

# 2. Sort baskets chronologically
baskets = baskets.sort_values(by=['customer_id', 'order_day', 'order_id'])

# 3. Group baskets by customer to get user sequences
user_sequences = baskets.groupby('customer_id')['product_id'].apply(list).to_dict()

# 4. Train/Test Split (Leave-One-Out)
# We use all but the last basket for training, and the last basket for testing NBR
train_seqs = {}
test_seqs = {}

for user, seq in user_sequences.items():
    if len(seq) > 1: # We need at least one to train, one to test
        train_seqs[user] = seq[:-1]
        test_seqs[user] = seq[-1]
    else:
        # Skip users with only 1 basket for testing
        train_seqs[user] = seq

print(f"Users with enough baskets for NBR Testing: {len(test_seqs)}")
print(f"Total Users for Training: {len(train_seqs)}")

# 5. TIFU-KNN: Building Temporal PIF Vectors
print("Building Temporal PIF Vectors...")
r_b = 0.9 # Time decay factor parameter (recent baskets matter more)

user_pif_vectors = {}
for user, seq in tqdm(train_seqs.items(), desc="Calculating PIF"):
    vector = collections.defaultdict(float)
    num_baskets = len(seq)
    
    for i, basket in enumerate(seq):
        # Time decay weight for basket i
        weight = math.pow(r_b, num_baskets - 1 - i)
        for item in basket:
            vector[item] += weight
            
    user_pif_vectors[user] = dict(vector)
    
print("TIFU-KNN Models (PIF Vectors) Built Successfully!")



# Phase 4: Nearest Neighbors & NBR Evaluation
from sklearn.metrics.pairwise import cosine_similarity
import scipy.sparse as sp

print("Preparing for KNN Computation...")

# We need to map product_ids to column indices for the user-item matrix
all_items = set()
for seq in train_seqs.values():
    for basket in seq:
        for item in basket:
            all_items.add(item)

item_to_idx = {item: idx for idx, item in enumerate(list(all_items))}
idx_to_item = {idx: item for item, idx in item_to_idx.items()}
num_items = len(all_items)

# Build a sparse matrix of user PIF vectors
user_list = list(user_pif_vectors.keys())
user_to_idx = {user: idx for idx, user in enumerate(user_list)}

rows = []
cols = []
data = []

# Using tqdm to show progress for matrix building
for u_idx, user in tqdm(enumerate(user_list), total=len(user_list), desc="Building PIF Matrix"):
    vector = user_pif_vectors[user]
    for item, val in vector.items():
        if item in item_to_idx:
            rows.append(u_idx)
            cols.append(item_to_idx[item])
            data.append(val)

pif_matrix = sp.csr_matrix((data, (rows, cols)), shape=(len(user_list), num_items))

print("\n
Computing User-User Similarity Matrix... (This may take a moment)")
# Cosine Similarity between all users based on their Temporal PIF
user_similarity = cosine_similarity(pif_matrix)

# Blending parameter alpha (weight of personal history vs neighbors)
alpha = 0.7 
# Neighborhood size K
K = 300 

print(f"Evaluating TIFU-KNN (Alpha={alpha}, K={K})...")
recall_at_10_list = []
recall_at_20_list = []
ndcg_at_10_list = []
ndcg_at_20_list = []

def get_ndcg(ground_truth, predicted_top_k, k):
    dcg = 0.0
    idcg = 0.0
    for i, item in enumerate(predicted_top_k[:k]):
        if item in ground_truth:
            dcg += 1.0 / math.log2(i + 2)
    for i in range(min(k, len(ground_truth))):
        idcg += 1.0 / math.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

# Evaluate on a sample of test users to save time in the notebook (e.g., first 1000 users with test baskets)
test_user_list = [u for u in user_list if u in test_seqs]
sample_users = test_user_list[:1000]

for u_idx, target_user in tqdm(enumerate(sample_users), total=len(sample_users), desc="Evaluation"):
    # Target user index in the big matrix
    matrix_idx = user_to_idx[target_user]
    
    ground_truth = set(test_seqs[target_user])
    if len(ground_truth) == 0:
        continue
        
    # Get top K neighbors
    sim_scores = user_similarity[matrix_idx].copy()
    # Set similarity to self to -1 to ignore self
    sim_scores[matrix_idx] = -1.0
    
    # Get indices of top K
    neighbor_indices = np.argsort(sim_scores)[-K:]
    
    # Predict using Target User's PIF
    target_pif = pif_matrix[matrix_idx].toarray()[0]
    
    # Sum neighbor vectors weighted by similarity
    neighbor_pifs = np.zeros(num_items)
    for n_idx in neighbor_indices:
        sim = sim_scores[n_idx]
        if sim > 0: # Only consider positive similarities
             neighbor_pifs += sim * pif_matrix[n_idx].toarray()[0]
                
    # Normalize neighbor predictions
    if neighbor_pifs.sum() > 0:
        neighbor_pifs = neighbor_pifs / neighbor_pifs.sum()
        
    # Normalize target PIF
    if target_pif.sum() > 0:
        target_pif = target_pif / target_pif.sum()
        
    # Blend: final score = alpha * Personal Pattern + (1 - alpha) * Neighbor Pattern
    final_scores = (alpha * target_pif) + ((1 - alpha) * neighbor_pifs)
    
    # Top N items
    top_indices = np.argsort(final_scores)[::-1][:20]
    top_items = [idx_to_item[idx] for idx in top_indices]
    
    # Recall
    hits_10 = len(ground_truth.intersection(top_items[:10]))
    recall_10 = hits_10 / len(ground_truth)
    recall_at_10_list.append(recall_10)
    
    hits_20 = len(ground_truth.intersection(top_items[:20]))
    recall_20 = hits_20 / len(ground_truth)
    recall_at_20_list.append(recall_20)
    
    # NDCG
    ndcg_10 = get_ndcg(ground_truth, top_items, 10)
    ndcg_at_10_list.append(ndcg_10)
    
    ndcg_20 = get_ndcg(ground_truth, top_items, 20)
    ndcg_at_20_list.append(ndcg_20)

print(f"\n
--- TIFU-KNN Evaluation Results (Sample Size: {len(sample_users)}) ---")
print(f"Recall@10: {np.mean(recall_at_10_list):.4f}")
print(f"Recall@20: {np.mean(recall_at_20_list):.4f}")
print(f"NDCG@10  : {np.mean(ndcg_at_10_list):.4f}")
print(f"NDCG@20  : {np.mean(ndcg_at_20_list):.4f}")
\n


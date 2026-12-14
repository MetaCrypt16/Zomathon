# ==========================================
# HYBRID CSAO RECOMMENDATION PIPELINE
# Copy and Paste these cells into your Jupyter Notebook!
# ==========================================

# -------------------------------------------------------------------------
# CELL 1: STAGE 0 - CART-LEVEL FEATURE ENGINEERING
# (Run this anytime after df_train is merged)
# -------------------------------------------------------------------------
import pandas as pd
import numpy as np
from tqdm import tqdm

print("Engineering Cart-Level Contextual Features...")

# Calculate total cart value and item count per order
cart_features = df_train.groupby('order_id').agg(
    cart_item_count=('product_id', 'count'),
    cart_total_price=('unit_price', 'sum') 
).reset_index()

# Merge back into df_train
if 'cart_item_count' not in df_train.columns:
    df_train = df_train.merge(cart_features, on='order_id', how='left')

# Fast dictionary to look up item prices later
item_prices = df_train[['product_id', 'unit_price']].drop_duplicates().set_index('product_id')['unit_price'].to_dict()

print("Cart-level features added!")

# -------------------------------------------------------------------------
# CELL 2: STAGE 1 - TIFU-KNN CANDIDATE GENERATION 
# (Run this AFTER your existing TIFU-KNN cells that build 'user_similarity' and 'pif_matrix')
# -------------------------------------------------------------------------
print("Stage 1: Generating Top 50 Candidates via TIFU-KNN...")

# Map which items a user's most recent restaurant actually sells (Business Constraint: Relevance)
user_vendors = df_train.groupby('customer_id')['vendor_id'].last().to_dict()
vendor_catalog = df_train.groupby('vendor_id')['product_id'].apply(set).to_dict()

user_candidates = {}

# We evaluate on users that have a 'test' basket
test_user_list = [u for u in user_list if u in test_seqs]
sample_users = test_user_list[:1500] # Adjust sample size for faster notebook execution

for u_idx, target_user in tqdm(enumerate(sample_users), total=len(sample_users), desc="Generating Candidates"):
    matrix_idx = user_to_idx[target_user]
    
    # Get top K neighbors
    sim_scores = user_similarity[matrix_idx].copy()
    sim_scores[matrix_idx] = -1.0 # Ignore self
    neighbor_indices = np.argsort(sim_scores)[-K:]
    
    # Blend neighbor and personal frequencies
    target_pif = pif_matrix[matrix_idx].toarray()[0]
    neighbor_pifs = np.zeros(num_items)
    for n_idx in neighbor_indices:
        sim = sim_scores[n_idx]
        if sim > 0: neighbor_pifs += sim * pif_matrix[n_idx].toarray()[0]
            
    if neighbor_pifs.sum() > 0: neighbor_pifs = neighbor_pifs / neighbor_pifs.sum()
    if target_pif.sum() > 0: target_pif = target_pif / target_pif.sum()
        
    final_scores = (alpha * target_pif) + ((1 - alpha) * neighbor_pifs)
    
    # Filter to only items sold by their current vendor
    recent_vendor = user_vendors.get(target_user)
    allowed_items = vendor_catalog.get(recent_vendor, set(all_items))
    
    # Extract Top 50 
    sorted_indices = np.argsort(final_scores)[::-1]
    top_50 = []
    for idx in sorted_indices:
        item = idx_to_item[idx]
        if item in allowed_items:
            top_50.append(item)
        if len(top_50) == 50:
            break
            
    user_candidates[target_user] = top_50

print("Stage 1 Candidates Generated!")


# -------------------------------------------------------------------------
# CELL 3: STAGE 2 - CONTEXTUAL XGBOOST RANKER
# -------------------------------------------------------------------------
import xgboost as xgb

print("Stage 2: Building Training Data for Contextual Ranker...")
ranker_data = []

for user, candidates in tqdm(user_candidates.items(), desc="Building Flashcards"):
    actual_next_basket = set(test_seqs[user])
    
    # Fetch User's context from their last order in the training set
    last_order_row = df_train[df_train['customer_id'] == user].iloc[-1]
    
    for item in candidates:
        # Target Label: Did they actually add it from the candidates?
        is_added = 1 if item in actual_next_basket else 0
        
        row = {
            'customer_id': user,
            'product_id': item,
            'is_added': is_added,
            'user_recency': last_order_row.get('user_recency', 0),
            'meal_time': last_order_row.get('meal_time', 'Unknown'),
            'cart_item_count': last_order_row.get('cart_item_count', 0),
            'cart_total_price': last_order_row.get('cart_total_price', 0),
            'item_price': item_prices.get(item, 0)
        }
        ranker_data.append(row)

df_ranker = pd.DataFrame(ranker_data)

# Convert Categorical 'meal_time' to numeric codes for XGBoost
df_ranker['meal_time_code'] = df_ranker['meal_time'].astype('category').cat.codes

features = ['user_recency', 'meal_time_code', 'cart_item_count', 'cart_total_price', 'item_price']
X = df_ranker[features]
y = df_ranker['is_added']

print(f"Training Contextual Ranker on {len(df_ranker)} samples...")
# Using scale_pos_weight to handle class imbalance (mostly 0s)
pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, n_jobs=-1, scale_pos_weight=pos_weight, random_state=42)
xgb_model.fit(X, y)
print("XGBoost Model Trained!")


# -------------------------------------------------------------------------
# CELL 4: EVALUATION AND FEATURE IMPORTANCE
# -------------------------------------------------------------------------
import matplotlib.pyplot as plt

print("Evaluating Hybrid CSAO Model...")
# Predict Probability of being "1" (added)
df_ranker['xgb_score'] = xgb_model.predict_proba(X)[:, 1]

hybrid_recall_10, hybrid_recall_20 = [], []
hybrid_ndcg_10, hybrid_ndcg_20 = [], []

for user, group in df_ranker.groupby('customer_id'):
    actual_next_basket = set(test_seqs[user])
    if not actual_next_basket: continue
        
    # Rank candidates by Contextual XGBoost Score
    ranked_items = group.sort_values('xgb_score', ascending=False)['product_id'].tolist()
    
    hits_10 = len(actual_next_basket.intersection(ranked_items[:10]))
    hybrid_recall_10.append(hits_10 / len(actual_next_basket))
    
    hits_20 = len(actual_next_basket.intersection(ranked_items[:20]))
    hybrid_recall_20.append(hits_20 / len(actual_next_basket))
    
    hybrid_ndcg_10.append(get_ndcg(actual_next_basket, ranked_items, 10))
    hybrid_ndcg_20.append(get_ndcg(actual_next_basket, ranked_items, 20))

print("\n--- Final Hybrid Evaluation Results ---")
print(f"Hybrid Recall@10: {np.mean(hybrid_recall_10):.4f}")
print(f"Hybrid Recall@20: {np.mean(hybrid_recall_20):.4f}")
print(f"Hybrid NDCG@10  : {np.mean(hybrid_ndcg_10):.4f}")
print(f"Hybrid NDCG@20  : {np.mean(hybrid_ndcg_20):.4f}")

# Plot Feature Importance to prove context matters!
plt.figure(figsize=(10, 6))
xgb.plot_importance(xgb_model, max_num_features=10, importance_type='gain', show_values=False)
plt.title("What drove the Add-On decisions? (XGBoost Feature Importance)")
plt.show()


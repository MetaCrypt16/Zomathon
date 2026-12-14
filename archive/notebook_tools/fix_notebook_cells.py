import json

filepath = 'd:/Zomathon/code1.ipynb'

try:
    with open(filepath, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # 1. Find the exact cell where TIFU-KNN code starts
    start_idx = -1
    for i, cell in enumerate(nb['cells']):
        source_text = ''.join(cell.get('source', []))
        if 'Structuring Data for TIFU-KNN' in source_text or 'Phase 3 & 4: TIFU-KNN Data Structuring & Implementation' in source_text:
            start_idx = i
            break
            
    if start_idx == -1:
        print("Could not find the start of TIFU-KNN cells to replace. Notebook might be missing it.")
    else:
        # Keep everything up to the start index
        nb['cells'] = nb['cells'][:start_idx]
        
        # 2. Add the clean, memory-safe TIFU-KNN Data Structuring cell
        cell_tifu_setup = """# Phase 3: TIFU-KNN Data Structuring & Implementation
import collections
import math
from tqdm import tqdm
import numpy as np

print("Structuring Data for TIFU-KNN...")

# 1. Group by order_id to get baskets
# We bypass .agg() here because product_id is a Categorical type and lists are unhashable!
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
print("\\nBuilding Temporal PIF Vectors...")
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
"""
        # 3. Add the PIF Matrix Setup cell
        cell_pif_matrix = """# Phase 4: Nearest Neighbors & NBR Evaluation Setup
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

rows, cols, data = [], [], []

# Using tqdm to show progress for matrix building
for u_idx, user in tqdm(enumerate(user_list), total=len(user_list), desc="Building PIF Matrix"):
    vector = user_pif_vectors[user]
    for item, val in vector.items():
        if item in item_to_idx:
            rows.append(u_idx)
            cols.append(item_to_idx[item])
            data.append(val)

pif_matrix = sp.csr_matrix((data, (rows, cols)), shape=(len(user_list), num_items))

# Blending parameter alpha 
alpha = 0.7 
# Neighborhood size K
K = 300 

print(f"PIF Sparse Matrix Built! Shape: {pif_matrix.shape}")
"""

        # 4. Hybrid Cart Level Features
        cell_cart_features = """# CELL 1: STAGE 0 - CART-LEVEL FEATURE ENGINEERING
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
"""
        # 5. Hybrid Stage 1 memory safe candidate generation
        cell_candidate_gen = """# CELL 2: STAGE 1 - MEMORY-SAFE CANDIDATE GENERATION 
from sklearn.metrics.pairwise import cosine_similarity

print("Stage 1: Generating Top 50 Candidates via TIFU-KNN...")

# Map which items a user's most recent restaurant actually sells (Business Constraint: Relevance)
user_vendors = df_train.groupby('customer_id')['vendor_id'].last().to_dict()
vendor_catalog = df_train.groupby('vendor_id')['product_id'].apply(set).to_dict()

user_candidates = {}

# We evaluate on users that have a 'test' basket
test_user_list = [u for u in user_list if u in test_seqs]
sample_users = test_user_list[:1500] 

# Generate Candidates safely, one user at a time
for target_user in tqdm(sample_users, desc="Generating Candidates"):
    matrix_idx = user_to_idx[target_user]
    
    # Extract the target user's PIF vector (shape: 1 x num_items)
    target_vector = pif_matrix[matrix_idx]
    
    # Memory Safe: Compute similarity of THIS user against all others, not all-vs-all
    # This returns an array of shape (1, len(user_list))
    sim_scores = cosine_similarity(target_vector, pif_matrix)[0]
    sim_scores[matrix_idx] = -1.0 # Ignore self
    
    # Get top K neighbors
    neighbor_indices = np.argsort(sim_scores)[-K:]
    
    # Blend neighbor and personal frequencies
    target_pif = target_vector.toarray()[0]
    neighbor_pifs = np.zeros(num_items)
    
    for n_idx in neighbor_indices:
        sim = sim_scores[n_idx]
        if sim > 0: 
            neighbor_pifs += sim * pif_matrix[n_idx].toarray()[0]
            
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
"""
        # 6. Hybrid Stage 2 xgboost
        cell_xgboost = """# CELL 3: STAGE 2 - CONTEXTUAL XGBOOST RANKER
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
if 'meal_time' in df_ranker.columns:
    df_ranker['meal_time_code'] = df_ranker['meal_time'].astype('category').cat.codes
else:
    df_ranker['meal_time_code'] = -1

features = ['user_recency', 'meal_time_code', 'cart_item_count', 'cart_total_price', 'item_price']
X = df_ranker[features]
y = df_ranker['is_added']

print(f"Training Contextual Ranker on {len(df_ranker)} samples...")
pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, n_jobs=-1, scale_pos_weight=pos_weight, random_state=42)
xgb_model.fit(X, y)
print("XGBoost Model Trained!")
"""
        # 7. Evaluation
        cell_eval = """# CELL 4: EVALUATION AND FEATURE IMPORTANCE
import matplotlib.pyplot as plt

def get_ndcg(ground_truth, predicted_top_k, k):
    dcg = 0.0
    idcg = 0.0
    for i, item in enumerate(predicted_top_k[:k]):
        if item in ground_truth:
            dcg += 1.0 / math.log2(i + 2)
    for i in range(min(k, len(ground_truth))):
        idcg += 1.0 / math.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

print("Evaluating Hybrid CSAO Model...")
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

print("\\n--- Final Hybrid Evaluation Results ---")
print(f"Hybrid Recall@10: {np.mean(hybrid_recall_10):.4f}")
print(f"Hybrid Recall@20: {np.mean(hybrid_recall_20):.4f}")
print(f"Hybrid NDCG@10  : {np.mean(hybrid_ndcg_10):.4f}")
print(f"Hybrid NDCG@20  : {np.mean(hybrid_ndcg_20):.4f}")

# Plot Feature Importance to prove context matters!
plt.figure(figsize=(10, 6))
xgb.plot_importance(xgb_model, max_num_features=10, importance_type='gain', show_values=False)
plt.title("What drove the Add-On decisions? (XGBoost Feature Importance)")
plt.show()
"""
        
        # 8. Inference script (Recommend Top N)
        cell_inference = """# CELL 5: CSAO RAIL REAL-TIME INFERENCE FUNCTION
def recommend_csao_addons(target_user, N=10):
    if target_user not in user_candidates:
        return "User not found in Stage 1 Candidate Generation."
        
    candidates = user_candidates[target_user]
    
    # Fetch User's current context
    last_order_row = df_train[df_train['customer_id'] == target_user].iloc[-1]
    
    inference_data = []
    
    meal_time_cats = df_ranker['meal_time'].astype('category').cat.categories if 'meal_time' in df_ranker.columns else []
    
    for item in candidates:
        meal_val = last_order_row.get('meal_time', 'Unknown')
        meal_code = meal_time_cats.get_loc(meal_val) if meal_val in meal_time_cats else -1
        
        row = {
            'user_recency': last_order_row.get('user_recency', 0),
            'meal_time_code': meal_code,
            'cart_item_count': last_order_row.get('cart_item_count', 0),
            'cart_total_price': last_order_row.get('cart_total_price', 0),
            'item_price': item_prices.get(item, 0)
        }
        inference_data.append(row)
        
    df_inference = pd.DataFrame(inference_data)
    
    # Get Probability Scores from XGBoost
    probabilities = xgb_model.predict_proba(df_inference)[:, 1]
    
    # Combine Items with their Scores
    results = list(zip(candidates, probabilities))
    
    # Sort by Probability (Descending)
    results.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\\n--- CSAO Rail Recommendations for User {target_user} ---")
    print(f"Current Context: {last_order_row.get('meal_time')}, Cart Value: ${last_order_row.get('cart_total_price'):.2f}")
    print("-" * 50)
    for i, (item, score) in enumerate(results[:N]):
        item_name = idx_to_item.get(item_to_idx.get(item, -1), f"Item_{item}")
        print(f"{i+1}. {item_name} (ID: {item}) | Probability: {score:.1%}")

# Try it out on a random user!
import random
random_user = random.choice(list(user_candidates.keys()))
recommend_csao_addons(random_user, N=10)
"""
        new_cells_source = [cell_tifu_setup, cell_pif_matrix, cell_cart_features, cell_candidate_gen, cell_xgboost, cell_eval, cell_inference]
        for src in new_cells_source:
             nb['cells'].append({
                 "cell_type": "code",
                 "execution_count": None,
                 "metadata": {},
                 "outputs": [],
                 "source": [line + "\\n" for line in src.split("\\n")]
             })
             
        # Write back to notebook
        with open('d:/Zomathon/code1.ipynb', 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
            
        print("Notebook successfully cleaned and updated.")

except Exception as e:
    print(f"Error checking notebook: {e}")

import json

filepath = 'd:/Zomathon/code1.ipynb'

cell1 = """# Phase 3 & 4: TIFU-KNN Data Structuring & Implementation
import collections
import math
from tqdm import tqdm
import numpy as np

print("Structuring Data for TIFU-KNN...")

# 1. Group by order_id to get baskets
# Optimization: if product_id is already a list, we might not need to aggregate, but let's assume it's flat lines.
if 'product_id' in df_train.columns and not isinstance(df_train['product_id'].iloc[0], list):
    baskets = df_train.groupby('order_id').agg({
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

cell2 = """# Phase 4: Nearest Neighbors & NBR Evaluation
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

print("\\nComputing User-User Similarity Matrix... (This may take a moment)")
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

print(f"\\n--- TIFU-KNN Evaluation Results (Sample Size: {len(sample_users)}) ---")
print(f"Recall@10: {np.mean(recall_at_10_list):.4f}")
print(f"Recall@20: {np.mean(recall_at_20_list):.4f}")
print(f"NDCG@10  : {np.mean(ndcg_at_10_list):.4f}")
print(f"NDCG@20  : {np.mean(ndcg_at_20_list):.4f}")
"""

with open(filepath, 'r', encoding='utf-8') as f:
    nb = json.load(f)

nb['cells'].append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + '\\n' for line in cell1.split('\\n')]
})

nb['cells'].append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + '\\n' for line in cell2.split('\\n')]
})

with open(filepath, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("TIFU-KNN Cells appended to notebook!")

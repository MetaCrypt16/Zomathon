import json
import os

filepath = 'd:/Zomathon/code1.ipynb'

if not os.path.exists(filepath):
    print(f"File not found: {filepath}")
    exit(1)

with open(filepath, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Keywords to identify cells to delete
keywords_to_delete = [
    'Starting Phase 3: Building ML Training Data',
    'Starting Phase 4: Merging Engineered Features into ML Dataset',
    'Starting Phase 5 & 6: XGBoost Model Training',
    'Baseline Model Evaluation',
    'Generating Top N Probability Rankings!',
    'is_added',
    'negative_target',
    'xgb_model',
]

cells_to_keep = []
deleted_indices = []

for i, cell in enumerate(nb['cells']):
    source_lines = cell.get('source', [])
    source_text = ''.join(source_lines)
    
    # Check if any keyword is in the source text
    if any(keyword in source_text for keyword in keywords_to_delete):
        deleted_indices.append(i)
        print(f"Deleting cell {i} matching a keyword.")
    else:
        # Also remove any markdown cells that seem related to the XGBoost evaluation
        if cell['cell_type'] == 'markdown' and 'XGBoost' in source_text and 'AUC' in source_text:
            deleted_indices.append(i)
            print(f"Deleting cell {i} (XGBoost Markdown).")
        else:
            cells_to_keep.append(cell)

print(f"Original cell count: {len(nb['cells'])}")
print(f"Cells deleted: {len(deleted_indices)}")
print(f"Remaining cell count: {len(cells_to_keep)}")

nb['cells'] = cells_to_keep

# Save the cleaned notebook
with open(filepath, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook cleaned successfully!")

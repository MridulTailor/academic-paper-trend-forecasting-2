import json
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import os

def parse_arxiv_data(filepath, min_year=2015, category_filter='cs.'):
    print(f"Parsing {filepath} (Filtering for {category_filter} and >= {min_year})...")

    records = []
    count = 0
    with open(filepath, 'r') as f:
        for line in tqdm(f, desc="Processing JSON Lines"):
            try:
                paper = json.loads(line)
                
                categories = paper.get('categories', '')
                has_target_cat = any(cat.startswith(category_filter) or cat == category_filter.strip('.') for cat in categories.split())
                if not has_target_cat:
                    continue
                
                update_date_str = paper.get('update_date', '')
                if not update_date_str:
                    continue
                
                year = int(update_date_str.split('-')[0])
                if year < min_year:
                    continue
                    
                year_month = update_date_str[:7]
                
                records.append({
                    'id': paper.get('id', ''),
                    'title': paper.get('title', '').replace('\n', ' ').strip(),
                    'abstract': paper.get('abstract', '').replace('\n', ' ').strip(),
                    'categories': categories,
                    'year_month': year_month
                })
                
            except json.JSONDecodeError:
                continue
            
            count += 1
            
            # Optional: Stop early if testing
            # if len(records) > 10000: break
            
    print(f"Extracted {len(records)} relevant papers.")
    return pd.DataFrame(records)

if __name__ == "__main__":
    DATA_PATH = "/scratch/mtailor1/arxiv/raw/arxiv-metadata-oai-snapshot.json"
    OUTPUT_PATH = "/scratch/mtailor1/arxiv/processed/processed_arxiv.csv"
    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please ensure the file exists.")
        
    df = parse_arxiv_data(DATA_PATH, min_year=2015, category_filter='cs.')
    
    print(f"Saving processed data to {OUTPUT_PATH}...")
    df.to_csv(OUTPUT_PATH, index=False)
    print("Data preprocessing complete!")

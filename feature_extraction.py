import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics.pairwise import cosine_similarity
import os

def extract_features(data_path="/scratch/mtailor1/arxiv/processed/processed_arxiv.csv", n_topics=20):
    print("Loading preprocessed data...")
    df = pd.read_csv(data_path)
    df.dropna(subset=['title', 'abstract', 'year_month'], inplace=True)
    
    print(f"Loaded {len(df)} papers.")
    
    print("Combining text fields...")
    df['text'] = df['title'] + " " + df['abstract']
    
    print("Computing TF-IDF...")
    tfidf = TfidfVectorizer(max_features=10000, stop_words='english')
    X_tfidf = tfidf.fit_transform(df['text'])
    
    print(f"Running NMF to extract {n_topics} topics...")
    nmf = NMF(n_components=n_topics, random_state=42, max_iter=200)
    W = nmf.fit_transform(X_tfidf)
    H = nmf.components_

    print("Extracting Top Words for Each Topic...")
    feature_names = tfidf.get_feature_names_out()
    
    os.makedirs('/scratch/mtailor1/arxiv/features', exist_ok=True)
    with open('/scratch/mtailor1/arxiv/features/topic_words.txt', 'w') as f:
        for topic_idx, topic in enumerate(H):
            top_features_ind = topic.argsort()[:-11:-1]
            top_features = [feature_names[i] for i in top_features_ind]
            
            label = f"Topic {topic_idx}: {', '.join(top_features)}"
            print(label)
            f.write(label + '\n')
    
    print("Assigning topics to papers...")
    df['topic'] = np.argmax(W, axis=1)
    
    print("Computing temporal topic volumes...")
    volume_df = df.groupby(['year_month', 'topic']).size().reset_index(name='volume')
    
    volume_pivot = volume_df.pivot(index='year_month', columns='topic', values='volume').fillna(0)
    
    volume_pivot = volume_pivot.sort_index()
    months = volume_pivot.index.values
    volumes_matrix = volume_pivot.values
    
    print("Computing topic similarity matrix...")
    adj_matrix = cosine_similarity(H)
    
    print("Saving features to disk...")
    os.makedirs('/scratch/mtailor1/arxiv/features', exist_ok=True)
    np.save("/scratch/mtailor1/arxiv/features/topic_volumes.npy", volumes_matrix)
    np.save("/scratch/mtailor1/arxiv/features/topic_similarity.npy", adj_matrix)
    np.save("/scratch/mtailor1/arxiv/features/months.npy", months, allow_pickle=True)
    
    print("Feature extraction complete!")

if __name__ == "__main__":
    extract_features()

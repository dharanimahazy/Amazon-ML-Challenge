import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz
import lightgbm as lgb
import os
from tqdm import tqdm

# Constants
DATA_DIR = "../../dataset/test/"
OUT_DIR = "../../output/"
os.makedirs(OUT_DIR, exist_ok=True)

def load_data():
    """Reads TSV files strictly with tab separators to avoid silent single-column parsing."""
    s1 = pd.read_csv(os.path.join(DATA_DIR, "test_source1.tsv"), sep="\t").fillna("")
    s2 = pd.read_csv(os.path.join(DATA_DIR, "test_source2.tsv"), sep="\t").fillna("")
    s3 = pd.read_csv(os.path.join(DATA_DIR, "test_source3.tsv"), sep="\t").fillna("")
    return s1, s2, s3

def generate_candidates(s1, s2, s3, top_k=15):
    """
    Stage 1: Blocking using TF-IDF character n-grams.
    Combines name and address to find plausible matches quickly.
    """
    print("Building TF-IDF indices for Blocking...")
    s1['text'] = s1['business_name'] + " " + s1['business_address']
    s2['text'] = s2['business_name'] + " " + s2['business_address']
    s3['text'] = s3['business_name'] + " " + s3['business_address']
    
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=50000)
    
    # Fit on all data to share vocabulary
    all_text = pd.concat([s1['text'], s2['text'], s3['text']])
    vectorizer.fit(all_text)
    
    vec_s1 = vectorizer.transform(s1['text'])
    vec_s2 = vectorizer.transform(s2['text'])
    vec_s3 = vectorizer.transform(s3['text'])
    
    candidates = {}
    
    print("Computing Source 1 to Source 2 candidates...")
    sim_s2 = cosine_similarity(vec_s1, vec_s2)
    print("Computing Source 1 to Source 3 candidates...")
    sim_s3 = cosine_similarity(vec_s1, vec_s3)
    
    for i, s1_row in tqdm(s1.iterrows(), total=len(s1), desc="Extracting Top-K"):
        s1_id = s1_row['entity_id']
        
        # Get top indices for S2
        top_s2_idx = np.argsort(sim_s2[i])[-top_k:][::-1]
        s2_cands = [s2.iloc[idx]['entity_id'] for idx in top_s2_idx if sim_s2[i][idx] > 0.1]
        
        # Get top indices for S3
        top_s3_idx = np.argsort(sim_s3[i])[-top_k:][::-1]
        s3_cands = [s3.iloc[idx]['entity_id'] for idx in top_s3_idx if sim_s3[i][idx] > 0.1]
        
        candidates[s1_id] = s2_cands + s3_cands
        
    return candidates, s1, s2, s3

def extract_features(s1_row, cand_row):
    """Stage 2: Generate pairwise features for the ML model."""
    name1, name2 = s1_row['business_name'], cand_row['business_name']
    addr1, addr2 = s1_row['business_address'], cand_row['business_address']
    
    return {
        'name_ratio': fuzz.ratio(name1, name2),
        'name_token_sort': fuzz.token_sort_ratio(name1, name2),
        'addr_ratio': fuzz.ratio(addr1, addr2),
        'country_match': int(s1_row['country'] == cand_row['country'])
    }

def main():
    s1, s2, s3 = load_data()
    s2_dict = s2.set_index('entity_id').to_dict('index')
    s3_dict = s3.set_index('entity_id').to_dict('index')
    
    cands_dict, s1, _, _ = generate_candidates(s1, s2, s3)
    
    # Save candidate_pairs.tsv
    with open(os.path.join(OUT_DIR, "candidate_pairs.tsv"), "w") as f_cand:
        f_cand.write("source1_entity_id\tcandidate_entity_ids\n")
        for s1_id, cand_list in cands_dict.items():
            f_cand.write(f"{s1_id}\t{','.join(cand_list)}\n")
            
    # Simulate Model Scoring (Replace with loaded LightGBM model in production)
    print("Scoring candidates...")
    with open(os.path.join(OUT_DIR, "matching_results.tsv"), "w") as f_match:
        f_match.write("source1_entity_id\tmatched_entity_ids\n")
        
        for i, s1_row in tqdm(s1.iterrows(), total=len(s1), desc="Scoring"):
            s1_id = s1_row['entity_id']
            cand_ids = cands_dict[s1_id]
            
            final_matches = []
            # Decision threshold for F0.5 optimization
            THRESHOLD = 85.0 
            
            for cid in cand_ids:
                cand_row = s2_dict[cid] if cid.startswith("S2") else s3_dict[cid]
                feats = extract_features(s1_row, cand_row)
                
                # Heuristic stand-in for model.predict_proba()
                score = (feats['name_token_sort'] * 0.6) + (feats['addr_ratio'] * 0.4)
                if feats['country_match'] == 1 and score > THRESHOLD:
                    final_matches.append(cid)
            
            f_match.write(f"{s1_id}\t{','.join(final_matches)}\n")

    print("Pipeline complete. Validate using utils/validate_submission.py before uploading.")

if __name__ == "__main__":
    main()
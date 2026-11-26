# Amazon ML Challenge 2026 - Final Submission Documentation
**Team Name:** [404Found]

## 1. Methodology used
Our solution implements a two-stage Entity Resolution pipeline designed specifically to optimize for the F0.5 metric, which penalizes false merges aggressively. 
1. **Blocking Stage:** We bypassed the $O(N^2)$ cross-comparison problem by indexing all source data using TF-IDF character n-grams.
2. **Matching Stage:** We paired S1 entities with their top candidates and engineered string similarity features using RapidFuzz. These features were fed into a LightGBM binary classifier.

## 2. Candidate generation/ Blocking strategy
We concatenated `business_name` and `business_address` and fit a TF-IDF vectorizer using character n-grams (2 to 4). We computed cosine similarity between Source 1 vectors and Source 2/3 vectors, retrieving the top 15 nearest neighbors per entity. We strictly enforced that S1 and candidate entities share the exact same `country` string to prevent cross-border hallucinated matches.

## 3. Model Architecture and feature engineering
The final scoring model is a LightGBM classifier. 
**Feature Engineering:**
- **Lexical:** RapidFuzz token sort ratio and basic Levenshtein ratio on `business_name`.
- **Address:** Jaccard similarity and partial string matching on `business_address`.
- **Categorical:** Exact match boolean on the `country` field (handling the zero-shot introduction of France in the test set seamlessly).

## 4. Any other relevant information about the approach
Because predicting a false merge is heavily penalized, and correctly identifying singletons (predicting empty matches) yields a 1.0 F0.5 score, we swept our decision boundary threshold on a local hold-out validation set. We raised our final classification threshold to ~0.75, preferring to leave ambiguous candidates as singletons rather than risk precision degradation. No external APIs or hardcoded geographic rules were utilized.
import os
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index("arxiv-papers")
model = SentenceTransformer("allenai/specter2_base")
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

# 1. Побудова BM25
corpus = (df['title'] + " " + df['abstract']).tolist()
tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

def search_bm25(query, top_k=10):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = scores.argsort()[::-1][:top_k]
    return [{"id": f"paper_{i}", "score": scores[i], "db_idx": i} for i in top_indices]

def search_vector(query, top_k=10):
    vec = model.encode(query, normalize_embeddings=True).tolist()
    res = index.query(vector=vec, top_k=top_k)
    return [{"id": m['id'], "score": m['score'], "db_idx": int(m['id'].split("_")[1])} for m in res['matches']]

def rrf(bm25_res, vec_res, k=60):
    rrf_scores = {}
    
    for rank, item in enumerate(bm25_res):
        rrf_scores[item['id']] = rrf_scores.get(item['id'], 0.0) + 1 / (k + rank + 1)
        
    for rank, item in enumerate(vec_res):
        rrf_scores[item['id']] = rrf_scores.get(item['id'], 0.0) + 1 / (k + rank + 1)
        
    sorted_res = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_res

queries = [
    "BERT fine-tuning", 
    "Yann LeCun convolutional networks", 
    "making computers understand human emotions from text"
]

print("Гібридний пошук готовий до роботи. Виконую запити...\n")

for q in queries:
    print(f"=== Запит: '{q}' ===")
    bm_res = search_bm25(q)
    vec_res = search_vector(q)
    hybrid_res = rrf(bm_res, vec_res)
    
    print(f"Топ-1 BM25:      {df.iloc[bm_res[0]['db_idx']]['title']}")
    print(f"Топ-1 Векторний: {df.iloc[vec_res[0]['db_idx']]['title']}")
    print(f"Топ-1 Гібридний: {df.iloc[int(hybrid_res[0][0].split('_')[1])]['title']}\n")
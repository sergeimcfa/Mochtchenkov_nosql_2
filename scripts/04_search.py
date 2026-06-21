import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

query_text = "teaching machines to recognize objects in pictures"
query_embedding = model.encode(query_text, normalize_embeddings=True).tolist()

res_unfiltered = index.query(vector=query_embedding, top_k=TOP_K, include_metadata=True)
print("\n--- Чистий семантичний пошук ---")
for m in res_unfiltered['matches']:
    print(f"[{m['score']:.4f}] {m['metadata']['title']}")

res_filtered = index.query(
    vector=query_embedding,
    top_k=TOP_K,
    include_metadata=True,
    filter={"category": {"$eq": "cs.LG"}, "year": {"$gte": 2019}}
)
print("\n--- Пошук з фільтрацією (cs.LG, >=2019) ---")
for m in res_filtered['matches']:
    print(f"[{m['score']:.4f}] {m['metadata']['title']}")

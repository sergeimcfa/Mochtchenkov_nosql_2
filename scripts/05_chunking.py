import os
import re
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer("allenai/specter2_base")
df = pd.read_parquet("data/arxiv_subset.parquet")

df['abstract_len'] = df['abstract'].apply(len)
top_30 = df.nlargest(30, 'abstract_len').reset_index(drop=True)

def fixed_chunking(text, words_per_chunk=50, overlap=10):
    words = text.split()
    chunks = []
    for i in range(0, len(words), words_per_chunk - overlap):
        chunk = " ".join(words[i:i + words_per_chunk])
        if chunk: chunks.append(chunk)
    return chunks

def create_and_fill_index(index_name, chunk_func):
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name, dimension=768, metric="dotproduct",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    index = pc.Index(index_name)
    records = []
    for i, row in top_30.iterrows():
        chunks = chunk_func(row['abstract'])
        encoded = model.encode(chunks, normalize_embeddings=True)
        for j, (chunk_text, vec) in enumerate(zip(chunks, encoded)):
            records.append({
                "id": f"{row['id']}_chunk_{j}",
                "values": vec.tolist(),
                "metadata": {"title": row['title'], "text": chunk_text[:1000]}
            })
    for i in range(0, len(records), 100):
        index.upsert(vectors=records[i:i+100])
    return index

idx_fixed = create_and_fill_index("arxiv-chunks-fixed", fixed_chunking)
print("Індекс чанків створено та заповнено.")

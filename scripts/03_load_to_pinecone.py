import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

if INDEX_NAME not in pc.list_indexes().names():
    print(f"Створення індексу {INDEX_NAME}...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="dotproduct",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

records_to_upsert = []
for i in range(len(df)):
    row = df.iloc[i]
    metadata = {
        "arxiv_id": str(row["id"]),
        "title": str(row["title"]),
        "abstract": str(row["abstract"])[:500],
        "authors": str(row["authors"])[:200],
        "year": int(row["year"]),
        "category": str(row["category"])
    }
    records_to_upsert.append({
        "id": f"paper_{i}",
        "values": embeddings[i].tolist(),
        "metadata": metadata
    })

print("Завантаження в Pinecone...")
for i in tqdm(range(0, len(records_to_upsert), BATCH_SIZE), desc="Upserting"):
    batch = records_to_upsert[i:i + BATCH_SIZE]
    index.upsert(vectors=batch)

print("Завантаження завершено успішно.")

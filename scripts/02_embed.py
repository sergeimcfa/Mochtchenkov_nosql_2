import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"

os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_parquet(INPUT_PARQUET)
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

print(f"Завантаження моделі {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)

print("Генерація ембеддингів...")
embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

print(f"Загальна кількість оброблених текстів: {len(texts)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.4f}")

np.save(OUTPUT_FILE, embeddings)
print(f"Ембеддинги збережено у {OUTPUT_FILE}")

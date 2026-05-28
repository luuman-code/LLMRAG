# models/embedding.py
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
from sentence_transformers import SentenceTransformer
from config import model_config

# 本地缓存路径
LOCAL_MODEL_PATH = "C:/Users/LWB/.cache/BAAI/bge-large-zh-v1___5"


class EmbeddingModel:
    """Embedding model for text vectorization."""

    def __init__(self, model_name: str = None):
        if model_name is None:
            model_name = LOCAL_MODEL_PATH
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into embeddings.

        Args:
            texts: List of text strings to encode.

        Returns:
            numpy array of embeddings with shape (len(texts), embedding_dim).
        """
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings

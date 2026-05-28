# models/reranker.py
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import CrossEncoder
from config import model_config

# 本地缓存路径
LOCAL_RERANKER_PATH = "C:/Users/LWB/.cache/BAAI/bge-reranker-base"


class RerankerModel:
    """Reranker model for relevance scoring."""

    def __init__(self, model_name: str = None):
        if model_name is None:
            model_name = LOCAL_RERANKER_PATH
        self.model_name = model_name
        self.available = False
        try:
            self.model = CrossEncoder(model_name, max_length=512)
            self.available = True
            print(f"Reranker模型加载成功: {model_name}")
        except Exception as e:
            print(f"警告: Reranker模型加载失败 ({model_name}): {e}")
            print("将使用向量相似度作为后备排序")
            self.model = None

    def rerank(self, query: str, documents: list[str], top_k: int = None) -> list[tuple[int, float]]:
        """Rerank documents based on query relevance.

        Args:
            query: The query string.
            documents: List of document strings to rerank.
            top_k: Optional number of top results to return.

        Returns:
            List of tuples (document_index, score) sorted by relevance.
        """
        if not self.available or self.model is None:
            # 返回原始顺序，score为0
            if top_k is None:
                top_k = len(documents)
            return [(i, 0.0) for i in range(min(top_k, len(documents)))]

        pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(pairs)

        if top_k is not None:
            top_k = min(top_k, len(documents))
        else:
            top_k = len(documents)

        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(idx, float(scores[idx])) for idx in ranked_indices]

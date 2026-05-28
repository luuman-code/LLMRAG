"""
ML Classifier for Document Type Routing

This module provides a real ML-based document type classifier that:
- Uses sentence-transformers for query embeddings
- Trains a lightweight classifier (Logistic Regression) for type prediction
- Predicts dynamic thresholds based on query difficulty
- Supports online learning from user feedback

Author: LLM RAG Team
"""

from __future__ import annotations

import json
import os
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import model_config, rag_config


# =============================================================================
# Training Data
# =============================================================================

# Pre-defined training data for initial model training
# Format: (query, doc_type)
TRAINING_DATA = [
    # Policy examples
    ("如何办理社保申报？", "policy"),
    ("社保政策有哪些规定？", "policy"),
    ("申报条件是什么？", "policy"),
    ("审批流程是什么？", "policy"),
    ("领取社保需要什么材料？", "policy"),
    ("缴纳标准是多少？", "policy"),
    ("关于住房公积金的规定", "policy"),
    ("医保报销政策", "policy"),
    ("失业保险金领取条件", "policy"),
    ("生育保险申报流程", "policy"),
    ("养老保险转移手续", "policy"),
    ("工伤认定标准", "policy"),
    ("社保待遇调整办法", "policy"),
    ("定点医疗机构管理", "policy"),
    ("药品报销目录", "policy"),

    # FAQ examples
    ("如何登录系统？", "faq"),
    ("怎么修改密码？", "faq"),
    ("联系谁咨询？", "faq"),
    ("请问客服电话是多少？", "faq"),
    ("如何查询余额？", "faq"),
    ("怎么绑定银行卡？", "faq"),
    ("在哪里查看？", "faq"),
    ("谁能帮我解决？", "faq"),
    ("好不好用？", "faq"),
    ("是这样吗？", "faq"),
    ("能不能办理？", "faq"),
    ("有没有这项服务？", "faq"),
    ("是免费的吗？", "faq"),
    ("需要多久到账？", "faq"),
    ("如何操作？", "faq"),

    # Manual examples
    ("设备操作手册", "manual"),
    ("维护保养指南", "manual"),
    ("安装步骤说明", "manual"),
    ("使用说明在哪？", "manual"),
    ("技术规格参数", "manual"),
    ("如何设置网络？", "manual"),
    ("系统配置教程", "manual"),
    ("操作指南哪里找？", "manual"),
    ("按钮功能说明", "manual"),
    ("常见问题排查", "manual"),
    ("调试方法步骤", "manual"),
    ("参数设置指南", "manual"),
    ("维护周期多久？", "manual"),
    ("如何进行测试？", "manual"),
    ("操作规程手册", "manual"),

    # Report examples
    ("去年营收多少？", "report"),
    ("季度报告分析", "report"),
    ("年度总结数据", "report"),
    ("财务统计报表", "report"),
    ("业绩增长趋势", "report"),
    ("人员数据分析", "report"),
    ("运营指标报告", "report"),
    ("市场分析统计", "report"),
    ("数据变化趋势", "report"),
    ("报表在哪里看？", "report"),
    ("统计数据汇总", "report"),
    ("年度收入分析", "report"),
    ("利润报表", "report"),
    ("成本分析报告", "report"),
    ("经营业绩总结", "report"),

    # Legal examples
    ("合同违约金怎么算？", "legal"),
    ("违约责任条款", "legal"),
    ("合同协议内容", "legal"),
    ("法律规定有哪些？", "legal"),
    ("权利义务约定", "legal"),
    ("赔偿责任划分", "legal"),
    ("协议变更手续", "legal"),
    ("法律条款解读", "legal"),
    ("合同审核要点", "legal"),
    ("保密协议规定", "legal"),
    ("竞业限制条款", "legal"),
    ("知识产权归属", "legal"),
    ("免责声明内容", "legal"),
    ("法律风险提示", "legal"),
    ("合规要求说明", "legal"),
]

# Difficulty training data: (query, difficulty_score 0-1)
DIFFICULTY_TRAINING_DATA = [
    ("登录", 0.3),
    ("密码", 0.3),
    ("联系谁", 0.2),
    ("在哪", 0.2),
    ("有没有", 0.2),
    ("是吗", 0.2),
    ("如何办理社保申报？", 0.6),
    ("社保政策有哪些规定？", 0.7),
    ("申报条件是什么？", 0.5),
    ("审批流程是什么？", 0.6),
    ("关于住房公积金的规定", 0.8),
    ("XX政策文件第3章关于申请条件的规定", 0.9),
    ("公司年报中关于ESG的披露要求", 0.85),
    ("购房合同第8条违约责任条款", 0.9),
    ("设备操作手册中关于维护保养的步骤说明", 0.7),
    ("年度报表中关于营收数据的统计", 0.6),
]


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ModelMetrics:
    """Metrics for trained model."""
    accuracy: float
    precision: Dict[str, float]
    recall: Dict[str, float]
    f1: Dict[str, float]
    confusion_matrix: Dict[str, Dict[str, int]]


# =============================================================================
# ML Router Classifier
# =============================================================================

class MLRouterClassifier:
    """
    ML-based document type classifier using sentence-transformers.

    This classifier:
    1. Uses bge-large-zh embeddings for query representation
    2. Trains a Logistic Regression classifier for type prediction
    3. Supports online learning from user feedback
    4. Provides confidence scores for each prediction

    Attributes:
        embedding_model: SentenceTransformer model for embeddings
        classifier: Trained classifier for type prediction
        threshold_model: Simple model for difficulty/threshold prediction
        is_trained: Whether the model has been trained
        model_path: Path to save/load the trained model
    """

    MODEL_DIR = Path("data/ml_models")
    MODEL_FILE = MODEL_DIR / "router_classifier.pkl"

    def __init__(self, embedding_model_name: Optional[str] = None):
        """
        Initialize the ML classifier.

        Args:
            embedding_model_name: Optional custom embedding model name
        """
        self.embedding_model_name = embedding_model_name or model_config.EMBEDDING_MODEL
        self.embedding_model = None  # Lazy loaded
        self.classifier = None
        self.threshold_model = None
        self.is_trained = False
        self.label_encoder: Dict[str, int] = {}
        self.label_decoder: Dict[int, str] = {}
        self.type_thresholds: Dict[str, float] = {}  # Per-type base thresholds

        # Buffer for incremental learning samples
        self._incremental_samples: List[Tuple[str, str]] = []
        self._incremental_buffer_size = 20  # Retrain when buffer reaches this size

        # Try to load pre-trained model
        self._try_load_model()

    def _get_embedding_model(self):
        """Lazy load the embedding model."""
        if self.embedding_model is None:
            from models.embedding import EmbeddingModel
            # Try local cache first
            local_path = "C:/Users/LWB/.cache/BAAI/bge-large-zh-v1___5"
            if Path(local_path).exists():
                self.embedding_model = EmbeddingModel(local_path)
            else:
                self.embedding_model = EmbeddingModel(self.embedding_model_name)
        return self.embedding_model

    def _get_classifier(self):
        """Get or create the classifier."""
        if self.classifier is None:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            # We'll use a pipeline-like approach
            self.classifier = {
                'model': LogisticRegression(
                    max_iter=1000,
                    solver='lbfgs',
                    C=1.0,
                    class_weight='balanced',
                    random_state=42
                ),
                'scaler': StandardScaler()
            }
        return self.classifier

    def _try_load_model(self) -> bool:
        """Try to load a pre-trained model from disk."""
        if not self.MODEL_FILE.exists():
            return False

        try:
            with open(self.MODEL_FILE, 'rb') as f:
                data = pickle.load(f)

            self.classifier = data['classifier']
            self.label_encoder = data['label_encoder']
            self.label_decoder = data['label_decoder']
            self.threshold_model = data.get('threshold_model')
            self.type_thresholds = data.get('type_thresholds', {})
            self.is_trained = True
            return True
        except Exception:
            return False

    def _save_model(self) -> None:
        """Save the trained model to disk."""
        self.MODEL_DIR.mkdir(parents=True, exist_ok=True)

        data = {
            'classifier': self.classifier,
            'label_encoder': self.label_encoder,
            'label_decoder': self.label_decoder,
            'threshold_model': self.threshold_model,
            'type_thresholds': self.type_thresholds,
        }

        with open(self.MODEL_FILE, 'wb') as f:
            pickle.dump(data, f)

    def _extract_features(self, query: str) -> np.ndarray:
        """Extract features from query using embeddings + keyword features."""
        # Get embedding
        model = self._get_embedding_model()
        embedding = model.encode([query])[0]

        # Combine with keyword features
        keyword_features = self._extract_keyword_features(query)
        combined = np.concatenate([embedding, keyword_features])
        return combined

    def _extract_keyword_features(self, query: str) -> np.ndarray:
        """Extract keyword-based features."""
        features = []

        # Policy keywords
        policy_kws = ["规定", "政策", "条例", "办法", "制度", "申报", "审批", "领取", "缴纳"]
        features.append(sum(1 for kw in policy_kws if kw in query))

        # FAQ keywords
        faq_kws = ["如何", "怎么", "联系", "咨询", "请问", "吗", "哪里", "谁"]
        features.append(sum(1 for kw in faq_kws if kw in query))

        # Manual keywords
        manual_kws = ["手册", "指南", "说明", "操作", "使用", "安装", "配置", "步骤"]
        features.append(sum(1 for kw in manual_kws if kw in query))

        # Report keywords
        report_kws = ["报告", "报表", "统计", "分析", "总结", "年度", "季度", "营收", "数据"]
        features.append(sum(1 for kw in report_kws if kw in query))

        # Legal keywords
        legal_kws = ["合同", "协议", "法律", "条款", "违约", "责任", "赔偿", "义务"]
        features.append(sum(1 for kw in legal_kws if kw in query))

        # Query length
        features.append(len(query) / 100.0)  # Normalize

        # Has chapter reference
        import re
        has_chapter = 1.0 if re.search(r'第[一二三四五六七八九十百千零\d]+[条章节款项]', query) else 0.0
        features.append(has_chapter)

        return np.array(features, dtype=np.float32)

    def train(self, training_data: Optional[List[Tuple[str, str]]] = None) -> ModelMetrics:
        """
        Train the classifier on the provided data.

        Args:
            training_data: Optional custom training data. If None, uses default data.

        Returns:
            ModelMetrics with training performance
        """
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
        from sklearn.preprocessing import LabelEncoder

        # Use default data if not provided
        if training_data is None:
            training_data = TRAINING_DATA

        queries = [q for q, _ in training_data]
        labels = [l for _, l in training_data]

        # Encode labels
        self.label_encoder = {label: idx for idx, label in enumerate(sorted(set(labels)))}
        self.label_decoder = {idx: label for label, idx in self.label_encoder.items()}
        y = np.array([self.label_encoder[l] for l in labels])

        # Extract features
        X = np.array([self._extract_features(q) for q in queries])

        # Scale features
        clf = self._get_classifier()
        X_scaled = clf['scaler'].fit_transform(X)

        # Train classifier
        clf['model'].fit(X_scaled, y)
        y_pred = clf['model'].predict(X_scaled)

        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y, y_pred, average=None)
        conf_matrix = confusion_matrix(y, y_pred)

        # Build per-type metrics
        precision_dict = {}
        recall_dict = {}
        f1_dict = {}
        conf_matrix_dict = {}

        for idx, label in self.label_decoder.items():
            precision_dict[label] = float(precision[idx])
            recall_dict[label] = float(recall[idx])
            f1_dict[label] = float(f1[idx])
            conf_matrix_dict[label] = {
                self.label_decoder[j]: int(conf_matrix[idx][j])
                for j in range(len(conf_matrix[idx]))
            }

        self.is_trained = True

        # Calculate per-type base thresholds from training data
        self._calculate_type_thresholds(training_data)

        # Save model
        self._save_model()

        return ModelMetrics(
            accuracy=float(accuracy),
            precision=precision_dict,
            recall=recall_dict,
            f1=f1_dict,
            confusion_matrix=conf_matrix_dict
        )

    def _calculate_type_thresholds(self, training_data: List[Tuple[str, str]]) -> None:
        """Calculate base thresholds for each type based on training difficulty."""
        # Initialize thresholds with default
        default_threshold = getattr(rag_config, 'RETRIEVAL_QUALITY_THRESHOLD', 0.15)

        # For each type, estimate threshold based on query complexity
        type_complexity = defaultdict(list)
        for query, doc_type in training_data:
            # Calculate complexity score
            complexity = self._estimate_query_complexity(query)
            type_complexity[doc_type].append(complexity)

        # Calculate average complexity per type -> threshold
        for doc_type, complexities in type_complexity.items():
            avg_complexity = sum(complexities) / len(complexities)
            # Higher complexity -> higher threshold
            # Map complexity [0,1] to threshold [0.10, 0.25]
            threshold = 0.10 + avg_complexity * 0.15
            self.type_thresholds[doc_type] = threshold

        # Ensure all types have a threshold
        for label in self.label_decoder.values():
            if label not in self.type_thresholds:
                self.type_thresholds[label] = default_threshold

    def _estimate_query_complexity(self, query: str) -> float:
        """Estimate query complexity (0=easy, 1=hard)."""
        complexity = 0.5  # Default middle

        # Length factor
        if len(query) < 15:
            complexity -= 0.1
        elif len(query) > 40:
            complexity += 0.1

        # Has references
        import re
        if re.search(r'第[一二三四五六七八九十百千零\d]+[条章节款项]', query):
            complexity += 0.2
        if '关于' in query and '的规定' in query:
            complexity += 0.15
        if re.search(r'[，。、].{0,30}[，。、]', query):
            complexity += 0.1

        return max(0.0, min(1.0, complexity))

    def predict(self, query: str) -> Tuple[str, Dict[str, float], float]:
        """
        Predict document type for a query.

        Args:
            query: The query string

        Returns:
            Tuple of (predicted_type, confidence_scores, threshold)
            - predicted_type: The predicted document type
            - confidence_scores: Dict mapping types to confidence scores
            - threshold: Suggested threshold for this query
        """
        if not self.is_trained:
            # Return unknown if not trained
            return "unknown", {}, 0.15

        clf = self._get_classifier()
        features = self._extract_features(query)
        features_scaled = clf['scaler'].transform(features.reshape(1, -1))

        # Get prediction and probabilities
        pred_idx = clf['model'].predict(features_scaled)[0]
        pred_type = self.label_decoder[pred_idx]

        # Get probability scores
        probas = clf['model'].predict_proba(features_scaled)[0]
        confidence_scores = {
            self.label_decoder[idx]: float(proba)
            for idx, proba in enumerate(probas)
        }

        # Calculate dynamic threshold
        threshold = self._predict_threshold(query, pred_type, confidence_scores[pred_type])

        return pred_type, confidence_scores, threshold

    def _predict_threshold(self, query: str, pred_type: str, confidence: float) -> float:
        """Predict dynamic threshold based on query and prediction."""
        # Base threshold for the predicted type
        base_threshold = self.type_thresholds.get(pred_type, 0.15)

        # Complexity adjustment
        complexity = self._estimate_query_complexity(query)

        # Confidence adjustment
        # Low confidence -> higher threshold (need more evidence)
        # High confidence -> lower threshold (trust the prediction)
        if confidence < 0.4:
            complexity += 0.2
        elif confidence > 0.8:
            complexity -= 0.1

        # Calculate final threshold
        threshold = base_threshold * (0.7 + complexity * 0.6)

        # Clamp to reasonable range
        return max(0.05, min(threshold, 0.30))

    def predict_batch(self, queries: List[str]) -> List[Tuple[str, Dict[str, float], float]]:
        """Predict for multiple queries."""
        return [self.predict(q) for q in queries]

    def online_learn(self, query: str, actual_type: str, was_useful: bool) -> None:
        """
        Online learning from user feedback.

        This method records the feedback for future model improvement.
        In production, you would periodically retrain with accumulated feedback.

        Args:
            query: The query string
            actual_type: The actual correct document type
            was_useful: Whether the retrieval was useful
        """
        # Record feedback for analysis
        feedback_file = self.MODEL_DIR / "feedback.json"
        feedback_file.parent.mkdir(parents=True, exist_ok=True)

        feedback_entry = {
            'query': query,
            'predicted_type': None,  # Would need to track this
            'actual_type': actual_type,
            'was_useful': was_useful,
            'timestamp': time.time()
        }

        # Append to feedback file
        existing = []
        if feedback_file.exists():
            try:
                with open(feedback_file, 'r', encoding='utf-8') as f:
                    existing = json.load(f)
            except json.JSONDecodeError:
                pass

        existing.append(feedback_entry)

        # Keep last 1000 feedback entries
        existing = existing[-1000:]

        with open(feedback_file, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

    def add_training_samples(self, samples: List[Tuple[str, str]]) -> int:
        """
        Add training samples to the incremental learning buffer.

        Args:
            samples: List of (query, doc_type) tuples to add

        Returns:
            Number of samples in buffer
        """
        self._incremental_samples.extend(samples)
        return len(self._incremental_samples)

    def incremental_train(self, base_training_data: Optional[List[Tuple[str, str]]] = None) -> Tuple[bool, str]:
        """
        Incrementally train the model with buffered samples.

        This method:
        1. Combines base training data with buffered samples
        2. Retrains the model with expanded dataset
        3. Clears the buffer on success

        Args:
            base_training_data: Base training data to combine with. If None, uses default.

        Returns:
            Tuple of (success, message)
        """
        if len(self._incremental_samples) < 5:
            return False, f"Not enough samples in buffer ({len(self._incremental_samples)}) for incremental training"

        try:
            # Get base training data
            if base_training_data is None:
                base_training_data = TRAINING_DATA

            # Combine base data with incremental samples
            # Remove duplicates (keep newer samples)
            existing = set((q, t) for q, t in base_training_data)
            new_samples = [s for s in self._incremental_samples if s not in existing]
            combined_data = base_training_data + new_samples

            # Retrain with combined data
            metrics = self.train(combined_data)

            # Clear buffer on success
            self._incremental_samples.clear()

            return True, f"Incremental training successful. Added {len(new_samples)} new samples. Accuracy: {metrics.accuracy:.2%}"
        except Exception as e:
            return False, f"Incremental training failed: {str(e)}"

    def get_buffer_size(self) -> int:
        """Get the current number of samples in the incremental buffer."""
        return len(self._incremental_samples)

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the trained model."""
        return {
            'is_trained': self.is_trained,
            'model_path': str(self.MODEL_FILE),
            'embedding_model': self.embedding_model_name,
            'label_encoder': self.label_encoder,
            'type_thresholds': self.type_thresholds,
            'num_classes': len(self.label_encoder),
        }


# =============================================================================
# Singleton Instance
# =============================================================================

_classifier_instance: Optional[MLRouterClassifier] = None


def get_ml_classifier() -> MLRouterClassifier:
    """Get the global ML classifier singleton instance."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = MLRouterClassifier()
        # Train on first use if not already trained
        if not _classifier_instance.is_trained:
            print("Training ML classifier on first use...")
            metrics = _classifier_instance.train()
            print(f"ML classifier trained. Accuracy: {metrics.accuracy:.2%}")
    return _classifier_instance


def reset_ml_classifier() -> None:
    """Reset the global classifier instance (for testing)."""
    global _classifier_instance
    _classifier_instance = None


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "MLRouterClassifier",
    "get_ml_classifier",
    "reset_ml_classifier",
    "TRAINING_DATA",
    "DIFFICULTY_TRAINING_DATA",
    "ModelMetrics",
]

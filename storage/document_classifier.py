# storage/document_classifier.py
"""
Document Type Classifier - 基于云端 LLM 自动分类文档类型

使用 DeepSeek 云端模型分析文档内容，自动判断文档属于哪种类型：
- policy: 政策规定、申报流程、审批标准、条例办法等
- faq: 操作问题、使用方法、咨询联系、常见问题等
- manual: 设备操作、手册指南、步骤说明、技术文档等
- report: 数据报告、统计分析、业绩总结、年度报表等
- legal: 法律条款、合同协议、责任约定、违约条款等

Author: LLM RAG Team
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Optional, Dict

import requests

from config import rag_config


# =============================================================================
# Cloud LLM Configuration
# =============================================================================

CLOUD_LLM_CONFIG = {
    "mode": "cloud",
    "provider": "DeepSeek",
    "base_url": "https://api.deepseek.com",
    "api_key": os.getenv("DEEPSEEK_API_KEY", ""),  # 请通过环境变量设置
    "model": "deepseek-v4-flash",
    "max_tokens": 1024,
    "temperature": 0.3
}


# =============================================================================
# Prompt Template
# =============================================================================

DOCUMENT_CLASSIFICATION_PROMPT = """你是一个专业的文档分类专家。请分析以下文档内容，判断它属于哪种类型。

## 文档类型定义

- **policy**: 政策规定、申报流程、审批标准、条例办法、规章制度等
- **faq**: 操作问题、使用方法、咨询联系、常见问题解答、问答类文档
- **manual**: 设备操作、手册指南、步骤说明、技术文档、使用说明书
- **report**: 数据报告、统计分析、业绩总结、年度报告、数据报表
- **legal**: 法律条款、合同协议、责任约定、违约条款、协议规定

## 文档内容

{content}

## 输出要求

请以 JSON 格式输出，包含以下字段：
- doc_type: 类型（policy/faq/manual/report/legal）
- confidence: 置信度（high/medium/low）
- reason: 判断理由（20字以内）

输出格式：
{{"doc_type": "类型", "confidence": "high/medium/low", "reason": "理由"}}
"""

DOCUMENT_STRUCTURE_CLASSIFICATION_PROMPT = """你是一个专业的文档类型分析专家。请分析以下文档，判断它是单类型文档还是多类型文档。

## 文档类型定义
- **policy**: 政策规定、申报流程、审批标准、条例办法等
- **faq**: 操作问题、使用方法、咨询联系、常见问题等
- **manual**: 设备操作、手册指南、步骤说明、技术文档等
- **report**: 数据报告、统计分析、业绩总结、年度报告等
- **legal**: 法律条款、合同协议、责任约定、违约条款等

## 判断标准
- **单类型文档**: 整篇文档内容都属于同一类型（如：纯粹的政策文件、纯粹的FAQ手册）
- **多类型文档**: 文档中包含多种类型内容（如：政策文件中夹杂FAQ、手册中穿插表格）

## 文档内容
{content}

## 输出要求
请以 JSON 格式输出：
{{"is_single_type": true/false, "primary_type": "类型", "confidence": "high/medium/low", "reason": "理由"}}
"""

CHUNK_CLASSIFICATION_PROMPT = """你是一个专业的文档类型分类专家。请分析以下文本块，判断它属于哪些类型。

## 文档类型定义
- **policy**: 政策规定、申报流程、审批标准、条例办法等
- **faq**: 操作问题、使用方法、咨询联系、常见问题解答等
- **manual**: 设备操作、手册指南、步骤说明、技术文档等
- **report**: 数据报告、统计分析、业绩总结、年度报告等
- **legal**: 法律条款、合同协议、责任约定、违约条款等

## 判断规则
- 可以同时属于多种类型，也可以只属于一种类型
- 如果不确定属于某类型，返回 False
- 宁可少分类，不要错误分类

## 文本块内容
{chunk_content}

## 输出要求
请以 JSON 格式输出，对每种类型给出 True/False：
{{"policy": true/false, "faq": true/false, "manual": true/false, "report": true/false, "legal": true/false}}
"""

FILENAME_AND_CONTENT_CLASSIFICATION_PROMPT = """你是一个专业的文档类型分析专家。请分析文件名和文档内容，判断文档类型和结构。

## 文档类型定义
- **policy**: 政策规定、申报流程、审批标准、条例办法等
- **faq**: 操作问题、使用方法、咨询联系、常见问题等
- **manual**: 设备操作、手册指南、步骤说明、技术文档等
- **report**: 数据报告、统计分析、业绩总结、年度报告等
- **legal**: 法律条款、合同协议、责任约定、违约条款等

## 文件名
{filename}

## 文档内容（前2000字符）
{content}

## 分析任务
1. 根据文件名和文档内容判断文档类型
2. 根据文档内容判断文档结构：
   - **单类型文档**: 整篇文档内容都属于同一类型
   - **多类型文档**: 文档中包含多种类型内容（如：政策文件中夹杂FAQ）

## 输出要求
请以 JSON 格式输出：
{{"doc_type": "类型", "is_single_type": true/false, "confidence": "high/medium/low", "reason": "理由"}}
"""


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ClassificationResult:
    """文档分类结果"""
    doc_type: str
    confidence: str
    reason: str
    raw_response: Optional[str] = None
    generation_time_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "doc_type": self.doc_type,
            "confidence": self.confidence,
            "reason": self.reason,
            "raw_response": self.raw_response,
            "generation_time_ms": self.generation_time_ms,
            "error": self.error
        }


@dataclass
class DocumentStructureClassificationResult:
    """文档结构分类结果（单类型/多类型）"""
    is_single_type: bool
    primary_type: str
    confidence: str
    reason: str
    raw_response: Optional[str] = None
    generation_time_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "is_single_type": self.is_single_type,
            "primary_type": self.primary_type,
            "confidence": self.confidence,
            "reason": self.reason,
            "raw_response": self.raw_response,
            "generation_time_ms": self.generation_time_ms,
            "error": self.error
        }


@dataclass
class ChunkClassificationResult:
    """Chunk级多类型分类结果"""
    types: Dict[str, bool]
    raw_response: Optional[str] = None
    generation_time_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "types": self.types,
            "raw_response": self.raw_response,
            "generation_time_ms": self.generation_time_ms,
            "error": self.error
        }


# =============================================================================
# Document Classifier
# =============================================================================

class DocumentClassifier:
    """
    基于云端 LLM 的文档类型分类器

    使用 DeepSeek 云端模型分析文档内容，自动判断文档类型。

    Example:
        >>> classifier = DocumentClassifier()
        >>> result = classifier.classify("这是一份关于签证申请的政策规定...")
        >>> print(f"文档类型: {result.doc_type}, 置信度: {result.confidence}")
    """

    DOCUMENT_TYPES = ["policy", "faq", "manual", "report", "legal"]

    # 文件名关键词映射
    FILENAME_KEYWORDS = {
        "policy": [
            "政策", "规定", "条例", "办法", "申报", "审批", "制度",
            "规则", "规程", "规范", "标准", "准则", "细则",
            " regulation", "policy", "rule", "guideline"
        ],
        "faq": [
            "faq", "问答", "问题", "常见问题", "q&a", "qa",
            "如何", "怎么", "怎样", "什么", "为什么", "哪里",
            "faq", "question", "answer", "help", "使用指南"
        ],
        "manual": [
            "手册", "指南", "说明书", "操作手册", "使用手册",
            "技术文档", "技术手册", "使用说明", "操作指南",
            "manual", "guide", "instruction", "tutorial", "handbook"
        ],
        "report": [
            "报告", "年报", "分析", "统计", "总结", "报表",
            "业绩", "数据报告", "分析报告", "调研报告",
            "report", "annual", "statistics", "analysis", "summary"
        ],
        "legal": [
            "合同", "协议", "法律", "条款", "责任", "约定",
            "违约", "纠纷", "仲裁", "起诉", "判决",
            "contract", "agreement", "legal", "clause", "terms"
        ]
    }

    def classify_by_filename(self, filename: str) -> Optional[str]:
        """
        通过文件名快速判断文档类型

        Args:
            filename: 文件名（可以是完整路径或仅文件名）

        Returns:
            匹配的文档类型，如果没有匹配返回 None
        """
        if not filename:
            return None

        # 提取文件名（去掉路径和扩展名）
        import os
        basename = os.path.basename(filename)
        name_without_ext = os.path.splitext(basename)[0]

        # 转换为小写进行匹配
        name_lower = name_without_ext.lower()

        # 统计各类型关键词匹配次数
        type_scores = {dt: 0 for dt in self.DOCUMENT_TYPES}

        for doc_type, keywords in self.FILENAME_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in name_lower:
                    type_scores[doc_type] += 1

        # 找到得分最高的类型
        max_score = max(type_scores.values())
        if max_score == 0:
            return None  # 没有匹配到任何关键词

        # 返回得分最高的类型
        for doc_type, score in type_scores.items():
            if score == max_score:
                return doc_type

        return None

    def classify_document_full(self, filename: str, content: str) -> DocumentStructureClassificationResult:
        """
        一次性调用云端 LLM，同时分析文件名和文档内容

        Args:
            filename: 文件名（可以是完整路径或仅文件名）
            content: 文档内容（前2000字符用于分析）

        Returns:
            DocumentStructureClassificationResult 包含：
            - doc_type: 文档类型
            - is_single_type: 是否单类型文档
            - confidence: 置信度
            - reason: 判断理由
        """
        if not self.enabled:
            return DocumentStructureClassificationResult(
                is_single_type=True,
                primary_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="分类器未启用"
            )

        if not filename or not filename.strip():
            return DocumentStructureClassificationResult(
                is_single_type=True,
                primary_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="空文件名"
            )

        # 提取文件名（去掉路径和扩展名）
        import os
        basename = os.path.basename(filename)
        name_without_ext = os.path.splitext(basename)[0]

        # 截取文档内容
        truncated_content = content[:2000] if content else ""

        prompt = FILENAME_AND_CONTENT_CLASSIFICATION_PROMPT.format(
            filename=name_without_ext,
            content=truncated_content
        )
        start_time = time.perf_counter()

        try:
            raw_response = self._call_cloud_llm(prompt)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            result = self._parse_full_response(raw_response)

            return DocumentStructureClassificationResult(
                is_single_type=result["is_single_type"],
                primary_type=result["doc_type"],
                confidence=result["confidence"],
                reason=result["reason"],
                raw_response=raw_response,
                generation_time_ms=elapsed_ms
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return DocumentStructureClassificationResult(
                is_single_type=True,
                primary_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason=f"分类失败: {str(e)[:20]}",
                error=str(e),
                generation_time_ms=elapsed_ms
            )

    def _parse_full_response(self, raw_response: str) -> dict:
        """
        解析文件名+内容分类响应

        Args:
            raw_response: 原始响应文本

        Returns:
            dict with doc_type, is_single_type, confidence, reason
        """
        json_text = self._extract_json(raw_response)

        try:
            import json
            data = json.loads(json_text)

            doc_type = data.get("doc_type", "policy").lower().strip()
            is_single_type = bool(data.get("is_single_type", True))
            confidence = data.get("confidence", "medium").lower().strip()
            reason = data.get("reason", "").strip()

            # 验证 doc_type
            if doc_type not in self.DOCUMENT_TYPES:
                doc_type = self._map_doc_type(doc_type)

            # 验证 confidence
            if confidence not in ["high", "medium", "low"]:
                confidence = "medium"

            # 截断 reason
            if len(reason) > 50:
                reason = reason[:47] + "..."

            return {
                "doc_type": doc_type,
                "is_single_type": is_single_type,
                "confidence": confidence,
                "reason": reason
            }

        except Exception:
            return self._fallback_parse_full(raw_response)

    def _fallback_parse_full(self, raw_response: str) -> dict:
        """
        备用解析方法（文件名+内容分类）

        Args:
            raw_response: 原始响应

        Returns:
            dict with default values
        """
        response_lower = raw_response.lower()

        is_single_type = True
        if "多类型" in raw_response or "多类型文档" in raw_response:
            is_single_type = False

        doc_type = self.DOCUMENT_TYPES[0] if self.DOCUMENT_TYPES else "policy"
        for dt in self.DOCUMENT_TYPES:
            if dt in response_lower:
                doc_type = dt
                break

        confidence = "medium"
        if "高" in raw_response or "high" in response_lower:
            confidence = "high"
        elif "低" in raw_response or "不确定" in raw_response or "low" in response_lower:
            confidence = "low"

        reason = raw_response[:50] if raw_response else "解析失败"

        return {
            "doc_type": doc_type,
            "is_single_type": is_single_type,
            "confidence": confidence,
            "reason": reason
        }

    def classify_by_filename_llm(self, filename: str) -> ClassificationResult:
        """
        通过文件名让云端 LLM 判断文档类型

        Args:
            filename: 文件名（可以是完整路径或仅文件名）

        Returns:
            ClassificationResult 包含分类结果
        """
        if not self.enabled:
            return ClassificationResult(
                doc_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="分类器未启用"
            )

        if not filename or not filename.strip():
            return ClassificationResult(
                doc_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="空文件名"
            )

        # 提取文件名（去掉路径和扩展名）
        import os
        basename = os.path.basename(filename)
        name_without_ext = os.path.splitext(basename)[0]

        prompt = FILENAME_CLASSIFICATION_PROMPT.format(filename=name_without_ext)
        start_time = time.perf_counter()

        try:
            raw_response = self._call_cloud_llm(prompt)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            doc_type, confidence, reason = self._parse_response(raw_response)

            return ClassificationResult(
                doc_type=doc_type,
                confidence=confidence,
                reason=reason,
                raw_response=raw_response,
                generation_time_ms=elapsed_ms
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return ClassificationResult(
                doc_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason=f"分类失败: {str(e)[:20]}",
                error=str(e),
                generation_time_ms=elapsed_ms
            )

    def __init__(self, enabled: bool = True):
        """
        初始化文档分类器

        Args:
            enabled: 是否启用自动分类（当为 False 时，classify 返回默认类型）
        """
        self.enabled = enabled
        self.config = CLOUD_LLM_CONFIG

    def classify(self, content: str) -> ClassificationResult:
        """
        分类文档类型

        Args:
            content: 文档内容（取前 2000 字符用于分类）

        Returns:
            ClassificationResult 包含分类结果
        """
        if not self.enabled:
            return ClassificationResult(
                doc_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="分类器未启用"
            )

        if not content or not content.strip():
            return ClassificationResult(
                doc_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="空文档"
            )

        # 截取内容用于分类（避免过长影响判断）
        truncated_content = content[:2000]

        prompt = DOCUMENT_CLASSIFICATION_PROMPT.format(content=truncated_content)
        start_time = time.perf_counter()

        try:
            raw_response = self._call_cloud_llm(prompt)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            doc_type, confidence, reason = self._parse_response(raw_response)

            return ClassificationResult(
                doc_type=doc_type,
                confidence=confidence,
                reason=reason,
                raw_response=raw_response,
                generation_time_ms=elapsed_ms
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return ClassificationResult(
                doc_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason=f"分类失败: {str(e)[:20]}",
                error=str(e),
                generation_time_ms=elapsed_ms
            )

    def classify_document_structure(self, content: str) -> DocumentStructureClassificationResult:
        """
        判断文档是单类型还是多类型（使用云端 LLM）

        Args:
            content: 文档内容（取前 2000 字符用于分类）

        Returns:
            DocumentStructureClassificationResult 包含分类结果
        """
        if not self.enabled:
            return DocumentStructureClassificationResult(
                is_single_type=True,
                primary_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="分类器未启用"
            )

        if not content or not content.strip():
            return DocumentStructureClassificationResult(
                is_single_type=True,
                primary_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason="空文档"
            )

        # 截取内容用于分类（避免过长影响判断）
        truncated_content = content[:2000]

        prompt = DOCUMENT_STRUCTURE_CLASSIFICATION_PROMPT.format(content=truncated_content)
        start_time = time.perf_counter()

        try:
            raw_response = self._call_cloud_llm(prompt)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            result = self._parse_structure_response(raw_response)

            return DocumentStructureClassificationResult(
                is_single_type=result["is_single_type"],
                primary_type=result["primary_type"],
                confidence=result["confidence"],
                reason=result["reason"],
                raw_response=raw_response,
                generation_time_ms=elapsed_ms
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return DocumentStructureClassificationResult(
                is_single_type=True,
                primary_type=rag_config.DEFAULT_DOC_TYPE,
                confidence="low",
                reason=f"分类失败: {str(e)[:20]}",
                error=str(e),
                generation_time_ms=elapsed_ms
            )

    def classify_chunk(self, chunk_content: str, llm_client=None, model: str = None) -> ChunkClassificationResult:
        """
        对单个 Chunk 进行多类型分类（使用本地 LLM）

        Args:
            chunk_content: Chunk 文本内容
            llm_client: 本地 LLM 客户端（如果为 None，则回退到云端调用）
            model: 本地 LLM 模型名称

        Returns:
            ChunkClassificationResult 包含分类结果
        """
        if not chunk_content or not chunk_content.strip():
            return ChunkClassificationResult(
                types={dt: False for dt in self.DOCUMENT_TYPES}
            )

        prompt = CHUNK_CLASSIFICATION_PROMPT.format(chunk_content=chunk_content)
        start_time = time.perf_counter()

        try:
            if llm_client is not None and model is not None:
                # 使用本地 LLM
                raw_response = llm_client.generate(prompt, model=model)
            else:
                # 回退到云端 LLM
                raw_response = self._call_cloud_llm(prompt)

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            types = self._parse_chunk_response(raw_response)

            return ChunkClassificationResult(
                types=types,
                raw_response=raw_response,
                generation_time_ms=elapsed_ms
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return ChunkClassificationResult(
                types={dt: False for dt in self.DOCUMENT_TYPES},
                error=str(e),
                generation_time_ms=elapsed_ms
            )

    def classify_chunks_batch(self, chunks: List[str], llm_client=None, model: str = None) -> List[ChunkClassificationResult]:
        """
        批量对多个 Chunk 进行多类型分类

        Args:
            chunks: Chunk 文本内容列表
            llm_client: 本地 LLM 客户端
            model: 本地 LLM 模型名称

        Returns:
            List[ChunkClassificationResult] 每个 Chunk 的分类结果
        """
        results = []
        for chunk_content in chunks:
            result = self.classify_chunk(chunk_content, llm_client, model)
            results.append(result)
        return results

    def _parse_structure_response(self, raw_response: str) -> dict:
        """
        解析文档结构分类响应

        Args:
            raw_response: 原始响应文本

        Returns:
            dict with is_single_type, primary_type, confidence, reason
        """
        json_text = self._extract_json(raw_response)

        try:
            import json
            data = json.loads(json_text)

            is_single_type = bool(data.get("is_single_type", True))
            primary_type = data.get("primary_type", "policy").lower().strip()
            confidence = data.get("confidence", "medium").lower().strip()
            reason = data.get("reason", "").strip()

            # 验证 primary_type
            if primary_type not in self.DOCUMENT_TYPES:
                primary_type = self._map_doc_type(primary_type)

            # 验证 confidence
            if confidence not in ["high", "medium", "low"]:
                confidence = "medium"

            # 截断 reason
            if len(reason) > 50:
                reason = reason[:47] + "..."

            return {
                "is_single_type": is_single_type,
                "primary_type": primary_type,
                "confidence": confidence,
                "reason": reason
            }

        except Exception:
            return self._fallback_parse_structure(raw_response)

    def _parse_chunk_response(self, raw_response: str) -> Dict[str, bool]:
        """
        解析 Chunk 分类响应

        Args:
            raw_response: 原始响应文本

        Returns:
            Dict[str, bool] 每种类型的 True/False
        """
        json_text = self._extract_json(raw_response)

        default_types = {dt: False for dt in self.DOCUMENT_TYPES}

        try:
            import json
            data = json.loads(json_text)

            result = {}
            for dt in self.DOCUMENT_TYPES:
                value = data.get(dt, False)
                result[dt] = bool(value)

            return result

        except Exception:
            # 备用解析：尝试从文本中提取
            return self._fallback_parse_chunk(raw_response, default_types)

    def _fallback_parse_structure(self, raw_response: str) -> dict:
        """
        备用解析方法（文档结构）

        Args:
            raw_response: 原始响应

        Returns:
            dict with default values
        """
        response_lower = raw_response.lower()

        is_single_type = True
        if "多类型" in raw_response or "多类型文档" in raw_response:
            is_single_type = False

        primary_type = self.DOCUMENT_TYPES[0] if self.DOCUMENT_TYPES else "policy"
        for dt in self.DOCUMENT_TYPES:
            if dt in response_lower:
                primary_type = dt
                break

        confidence = "medium"
        if "高" in raw_response or "high" in response_lower:
            confidence = "high"
        elif "低" in raw_response or "不确定" in raw_response or "low" in response_lower:
            confidence = "low"

        reason = raw_response[:50] if raw_response else "解析失败"

        return {
            "is_single_type": is_single_type,
            "primary_type": primary_type,
            "confidence": confidence,
            "reason": reason
        }

    def _fallback_parse_chunk(self, raw_response: str, default_types: Dict[str, bool]) -> Dict[str, bool]:
        """
        备用解析方法（Chunk 分类）

        Args:
            raw_response: 原始响应
            default_types: 默认类型字典

        Returns:
            Dict[str, bool] 每种类型的 True/False
        """
        result = default_types.copy()
        response_lower = raw_response.lower()

        for dt in self.DOCUMENT_TYPES:
            if dt in response_lower:
                # 查找该类型附近的 true/false
                dt_pos = response_lower.find(dt)
                if dt_pos >= 0:
                    context = raw_response[max(0, dt_pos-5):min(len(raw_response), dt_pos+20)]
                    if "true" in context.lower() or "是" in context:
                        result[dt] = True

        return result

    def _call_cloud_llm(self, prompt: str) -> str:
        """
        调用云端 LLM

        Args:
            prompt: 提示词

        Returns:
            LLM 响应文本
        """
        # 清除代理设置，避免网络问题
        for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
            os.environ.pop(k, None)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config['api_key']}",
        }

        payload = {
            "model": self.config["model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.config["max_tokens"],
            "temperature": self.config["temperature"]
        }

        try:
            # DeepSeek 使用 /v1/chat/completions endpoint
            response = requests.post(
                f"{self.config['base_url']}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=60,
                proxies={'http': None, 'https': None}
            )
            response.raise_for_status()
            result = response.json()

            # 解析 OpenAI 格式响应
            if "choices" in result and len(result["choices"]) > 0:
                choice = result["choices"][0]
                if "message" in choice and "content" in choice["message"]:
                    content = choice["message"]["content"]
                    if content:
                        return content
                # 检查 reasoning_content (DeepSeek 特有)
                if "message" in choice and "reasoning_content" in choice["message"]:
                    reasoning = choice["message"]["reasoning_content"]
                    if reasoning:
                        return reasoning

            return str(result)

        except requests.exceptions.Timeout:
            raise RuntimeError("云端 LLM 调用超时")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"云端 LLM 调用失败: {e}")
        except Exception as e:
            raise RuntimeError(f"云端 LLM 调用异常: {e}")

    def _parse_response(self, raw_response: str) -> tuple:
        """
        解析 LLM 响应

        Args:
            raw_response: 原始响应文本

        Returns:
            Tuple of (doc_type, confidence, reason)
        """
        # 提取 JSON
        json_text = self._extract_json(raw_response)

        try:
            import json
            data = json.loads(json_text)

            doc_type = data.get("doc_type", "").lower().strip()
            confidence = data.get("confidence", "medium").lower().strip()
            reason = data.get("reason", "").strip()

            # 验证 doc_type
            if doc_type not in self.DOCUMENT_TYPES:
                doc_type = self._map_doc_type(doc_type)

            # 验证 confidence
            if confidence not in ["high", "medium", "low"]:
                confidence = "medium"

            # 截断 reason
            if len(reason) > 50:
                reason = reason[:47] + "..."

            return doc_type, confidence, reason

        except Exception:
            return self._fallback_parse(raw_response)

    def _extract_json(self, text: str) -> str:
        """
        从文本中提取 JSON

        Args:
            text: 原始文本

        Returns:
            提取的 JSON 字符串
        """
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            return json_match.group()
        return text

    def _map_doc_type(self, doc_type: str) -> str:
        """
        映射文档类型

        Args:
            doc_type: 输入的文档类型

        Returns:
            映射后的标准文档类型（一定是有效的 DocumentType）
        """
        mapping = {
            "政策": "policy",
            "政策文档": "policy",
            "规定": "policy",
            "问答": "faq",
            "问题": "faq",
            "操作": "manual",
            "手册": "manual",
            "指南": "manual",
            "报告": "report",
            "报表": "report",
            "法律": "legal",
            "合同": "legal",
            "协议": "legal",
        }

        for key, value in mapping.items():
            if key in doc_type:
                return value

        # 无法映射时返回第一个有效的 DocumentType，而不是 "default"
        return self.DOCUMENT_TYPES[0] if self.DOCUMENT_TYPES else "policy"

    def _fallback_parse(self, raw_response: str) -> tuple:
        """
        备用解析方法

        Args:
            raw_response: 原始响应

        Returns:
            Tuple of (doc_type, confidence, reason)
        """
        response_lower = raw_response.lower()

        # 查找文档类型
        doc_type = self.DOCUMENT_TYPES[0] if self.DOCUMENT_TYPES else "policy"  # 使用有效的默认类型
        for dt in self.DOCUMENT_TYPES:
            if dt in response_lower:
                doc_type = dt
                break

        # 查找置信度
        confidence = "medium"
        if "高" in raw_response or "high" in response_lower:
            confidence = "high"
        elif "低" in raw_response or "不确定" in raw_response or "low" in response_lower:
            confidence = "low"

        # 提取原因
        reason = raw_response
        for delimiter in ["\n", "```", "JSON"]:
            if delimiter in reason:
                reason = reason.split(delimiter)[0]

        reason = reason.strip()[:50] if reason else "解析失败"

        return doc_type, confidence, reason


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "DocumentClassifier",
    "ClassificationResult",
    "DocumentStructureClassificationResult",
    "ChunkClassificationResult",
    "CLOUD_LLM_CONFIG",
]

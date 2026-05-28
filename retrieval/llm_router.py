# retrieval/llm_router.py
"""
LLM-Based Query Router

This module provides intelligent query routing using a local lightweight LLM
to classify queries into document types based on semantic understanding.

Features:
- Document type classification
- Reference extraction (document, chapter, keyword)
- Hybrid extraction: keyword/regex coarse extraction + LLM refinement
- ChromaDB where filter construction

Author: LLM RAG Team
"""

from __future__ import annotations

import time
import re
import json as json_lib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from models.llm import LLMClient
from config import model_config, rag_config


# =============================================================================
# Constants
# =============================================================================

DOCUMENT_TYPES = ["policy", "faq", "manual", "report", "legal"]

ROUTING_PROMPT_TEMPLATE = """你是一个文档类型分类器。根据用户查询，判断应该从哪个文档库检索。

支持类型：
- policy: 政策规定、申报流程、审批标准、条例办法等
- faq: 操作问题、使用方法、咨询联系、常见问题等
- manual: 设备操作、手册指南、步骤说明、技术文档等
- report: 数据报告、统计分析、业绩总结、年度报表等
- legal: 法律条款、合同协议，责任约定、违约条款等

查询：{query}

请分析查询中是否包含以下引用信息：
1. 文档引用：如"XX政策文件"、"YY合同"等具体文档名
2. 章节引用：如"第X章"、"第X条"、"X.Y.Z"等章节编号
3. 关键词引用：如"关于XXX的规定"、"违约责任"等条款概念

请以 JSON 格式输出，包含以下字段：
- doc_type: 类型（policy/faq/manual/report/legal）
- confidence: 置信度（high/medium/low）
- reason: 判断理由（20字以内）
- document_reference: 提取的文档引用（没有则填null）
- chapter_reference: 提取的章节引用（没有则填null）
- keyword_reference: 提取的关键词引用（没有则填null）

输出格式：
{{"doc_type": "类型", "confidence": "high/medium/low", "reason": "理由",
  "document_reference": "XX文件", "chapter_reference": "第3章", "keyword_reference": "申请条件"}}
"""

# 文档类型关键词
DOC_TYPE_KEYWORDS = [
    '政策', '规定', '条例', '办法', '制度', '规程', '细则',
    '合同', '协议', '契约',
    '手册', '指南', '说明', '操作指南', '操作说明',
    '报告', '报表', '总结', '年报', '季度报告',
    '法律', '条款', '章程',
    '文件', '文档', '资料',
]

# 章节引用正则模式
CHAPTER_PATTERNS = [
    (r'第([一二三四五六七八九十百千零\d]+)[条章节款项]', 'zh_number'),
    (r'(\d+\.\d+(?:\.\d+)?)\s*(?:节|章)?', 'dot_number'),
]

# 关键词引用模式 - "关于XXX的规定" 系列
KEYWORD_PATTERNS_GUANYU = [
    r'关于([^的]+)的规定',
    r'关于([^的]+)的条款',
    r'关于([^的]+)的要求',
    r'关于([^的]+)的内容',
    r'关于([^的]+)的说明',
]

# 关键词引用模式 - 概念+后缀（仅匹配已知前缀，避免贪婪）
# 限制前缀只能是常见概念词，避免匹配任意长度字符串
KEYWORD_PATTERNS_SUFFIX = [
    r'(申请|材料|办理|审批|领取|缴纳|提取|转移|变更|注销|补缴|违约|民事|刑事|行政|连带|赔偿)条件',  # XX条件
    r'(申请|材料|办理|审批|领取|缴纳|提取|转移|变更|注销|补缴|违约|民事|刑事|行政|连带|赔偿)责任',  # XX责任
    r'(办理|申请|领取|审批|发放)流程',  # XX流程
    r'(缴纳|支付|补缴|退还|提取)标准',  # XX标准
    r'(适用|基本|一般|特殊|法定)原则',  # XX原则
    r'(主要|重要|关键|核心|基本)材料',  # XX材料
]


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class LLMRouteDecision:
    """Route decision from LLM-based router."""
    doc_type: str
    confidence: str
    reason: str
    raw_response: Optional[str] = None
    generation_time_ms: float = 0.0
    error: Optional[str] = None

    # 新增字段
    document_reference: Optional[str] = None  # 文档引用
    chapter_reference: Optional[str] = None   # 章节引用
    keyword_reference: Optional[str] = None   # 关键词引用
    where_filter: Optional[Dict] = None       # ChromaDB where 过滤器 (完整版，等同于最高级别)
    graded_filters: Optional[List] = None     # 分级过滤器列表 [(level, filter_dict), ...]
    enhanced_graded_filters: Optional[List] = None  # 增强分级过滤器列表 [(priority, (level, var_type, filter)), ...]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "doc_type": self.doc_type,
            "confidence": self.confidence,
            "reason": self.reason,
            "raw_response": self.raw_response,
            "generation_time_ms": self.generation_time_ms,
            "error": self.error,
            "document_reference": self.document_reference,
            "chapter_reference": self.chapter_reference,
            "keyword_reference": self.keyword_reference,
            "where_filter": self.where_filter,
            "graded_filters": self.graded_filters,
            "enhanced_graded_filters": self.enhanced_graded_filters,
        }


# =============================================================================
# LLM Router Class
# =============================================================================

class LLMRouter:
    """
    LLM-based query router with hybrid reference extraction.

    Features:
    - Document type classification using local LLM
    - Hybrid reference extraction (keyword/regex coarse + LLM refinement)
    - Automatic ChromaDB where filter construction

    Example:
        >>> router = LLMRouter()
        >>> decision = router.route("XX政策文件第3章关于申请条件的规定")
        >>> print(f"Type: {decision.doc_type}, doc_ref: {decision.document_reference}")
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Initialize the LLM Router.

        Args:
            llm_client: Optional LLM client. If None, creates a default one.
        """
        self.llm = llm_client or LLMClient()

    def route(self, query: str) -> LLMRouteDecision:
        """
        Route a query to the appropriate document type using LLM.

        Args:
            query: The query string to route

        Returns:
            LLMRouteDecision containing the routing decision and extracted references
        """
        if not query or not query.strip():
            return LLMRouteDecision(
                doc_type="unknown",
                confidence="low",
                reason="空查询"
            )

        # 步骤1：关键词/正则粗提取
        coarse_result = self._coarse_extract(query)

        # 步骤2：基于粗提取的精提取策略
        # 粗提取负责精确部分（章节编号），LLM 负责补充（关键词）
        if coarse_result['confidence'] == 'high':
            # 高置信度：以粗提取为主，LLM 补充
            doc_ref, chap_ref, key_ref = self._llm_refine(query, coarse_result)
        else:
            # 低置信度：LLM 主导精提取
            doc_ref, chap_ref, key_ref = self._llm_refine(query, coarse_result)

        # 步骤3：构建 where 过滤器
        where_filter = self._build_where_filter(doc_ref, chap_ref, key_ref)

        # 步骤3.5：构建分级过滤器列表（支持逐级回退）
        graded_filters = self._build_graded_where_filters(doc_ref, chap_ref, key_ref)

        # 步骤3.6：构建增强型分级过滤器（包含多种匹配变体）
        enhanced_graded_filters = self._build_enhanced_graded_filters(doc_ref, chap_ref, key_ref)

        # 步骤4：调用 LLM 进行文档类型分类
        prompt = ROUTING_PROMPT_TEMPLATE.format(query=query)
        start_time = time.perf_counter()

        try:
            raw_response = self.llm.generate(
                prompt=prompt,
                model=model_config.SMALL_MODEL
            )
            raw_response = raw_response.strip() if raw_response else ""
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return LLMRouteDecision(
                doc_type="unknown",
                confidence="low",
                reason=f"LLM调用失败",
                error=str(e),
                generation_time_ms=elapsed_ms,
                document_reference=doc_ref,
                chapter_reference=chap_ref,
                keyword_reference=key_ref,
                where_filter=where_filter,
                graded_filters=graded_filters,
                enhanced_graded_filters=enhanced_graded_filters
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # 解析 LLM 响应获取 doc_type 和 confidence
        doc_type, confidence, reason = self._parse_routing_response(raw_response)

        return LLMRouteDecision(
            doc_type=doc_type,
            confidence=confidence,
            reason=reason,
            raw_response=raw_response,
            generation_time_ms=elapsed_ms,
            document_reference=doc_ref,
            chapter_reference=chap_ref,
            keyword_reference=key_ref,
            where_filter=where_filter,
            graded_filters=graded_filters,
            enhanced_graded_filters=enhanced_graded_filters
        )

    def _coarse_extract(self, query: str) -> Dict[str, Any]:
        """
        关键词/正则粗提取引用信息

        Args:
            query: 用户查询

        Returns:
            dict: {
                'document_reference': str or None,
                'chapter_reference': str or None,
                'keyword_reference': str or None,
                'confidence': 'high'/'medium'/'low'
            }
        """
        result = {
            'document_reference': None,
            'chapter_reference': None,
            'keyword_reference': None,
            'confidence': 'low'
        }

        # 1. 提取章节引用
        chapter_ref, _ = self._extract_chapter_reference(query)
        result['chapter_reference'] = chapter_ref

        # 2. 提取文档引用
        doc_ref, _ = self._extract_document_reference(query)
        result['document_reference'] = doc_ref

        # 3. 提取关键词引用
        keyword_ref, _ = self._extract_keyword_reference(query)
        result['keyword_reference'] = keyword_ref

        # 4. 评估置信度
        result['confidence'] = self._evaluate_coarse_confidence(result, query)

        return result

    def _extract_chapter_reference(self, query: str) -> tuple:
        """提取章节引用"""
        for pattern, pattern_type in CHAPTER_PATTERNS:
            match = re.search(pattern, query)
            if match:
                return match.group(), pattern_type
        return None, None

    def _extract_document_reference(self, query: str) -> tuple:
        """提取文档引用 - 在"关于"之前找文档类型关键词"""
        # 找到"关于"的位置（如果有的话）
        guanyu_pos = query.find('关于')
        if guanyu_pos > 0:
            search_area = query[:guanyu_pos]
        else:
            # 如果没有"关于"，取查询的前半部分
            search_area = query[:len(query)//2 + 5]

        # 按关键词长度降序排列，确保先匹配长的
        sorted_keywords = sorted(DOC_TYPE_KEYWORDS, key=len, reverse=True)

        best_match = None
        best_length = 0

        for doc_keyword in sorted_keywords:
            pos = search_area.find(doc_keyword)
            if pos != -1:
                # 计算提取的文档名长度
                doc_name_length = pos + len(doc_keyword)
                # 选择最长的匹配（确保从头开始匹配）
                if pos == 0 and doc_name_length > best_length:
                    doc_name = search_area[:doc_name_length].strip()
                    # 清理前缀
                    doc_name = re.sub(r'^[请查看查阅]+', '', doc_name)
                    if doc_name:
                        best_match = doc_name
                        best_length = doc_name_length

        return best_match, 'keyword' if best_match else None

    def _extract_keyword_reference(self, query: str) -> tuple:
        """提取关键词引用"""

        # 模式1："关于XXX的规定" 系列
        for pattern in KEYWORD_PATTERNS_GUANYU:
            match = re.search(pattern, query)
            if match:
                keyword = match.group(1).strip()
                if keyword and len(keyword) >= 2:
                    return keyword, 'guanyu'

        # 模式2：概念+后缀（如"违约责任"、"申请条件"）
        for pattern in KEYWORD_PATTERNS_SUFFIX:
            match = re.search(pattern, query)
            if match:
                # 返回完整匹配（如"违约责任"），不只是前缀
                keyword = match.group(0).strip()
                if keyword and len(keyword) >= 2:
                    return keyword, 'suffix'

        # 模式3：如果有章节引用，尝试提取章节后面的概念
        chapter_match = re.search(r'第[一二三四五六七八九十百千零\d]+[条章节款项]([^关于]+)?', query)
        if chapter_match and chapter_match.group(1):
            after = chapter_match.group(1).strip()
            if len(after) >= 2:
                return after, 'post_chapter'

        return None, None

    def _evaluate_coarse_confidence(self, result: Dict, query: str) -> str:
        """评估粗提取结果的置信度"""
        score = 0

        if result['document_reference']:
            score += 1
        if result['chapter_reference']:
            score += 1
        if result['keyword_reference']:
            score += 1

        # 如果有"关于...的规定"结构，关键词置信度高
        if '关于' in query and '的规定' in query:
            score += 1

        if score >= 3:
            return 'high'
        elif score >= 2:
            return 'medium'
        return 'low'

    def _llm_refine(self, query: str, coarse_result: Dict) -> tuple:
        """
        使用 LLM 进行精提取

        策略：粗提取提供关键部分的线索，LLM 根据线索 + 原始查询进行格式化输出
        - 不能完全按照关键词提取结果直接返回
        - LLM 必须结合原始查询来验证和格式化

        Args:
            query: 用户原始查询
            coarse_result: 粗提取结果

        Returns:
            tuple: (document_reference, chapter_reference, keyword_reference)
        """
        # 粗提取结果作为线索
        doc_ref = coarse_result['document_reference']
        chap_ref = coarse_result['chapter_reference']
        key_ref = coarse_result['keyword_reference']

        # 构建提示词：使用 few-shot 帮助 LLM 理解任务
        prompt = f"""从查询中提取引用字段。

示例：
查询："购房合同第8条违约责任条款"
输出：{{"doc":"购房合同","chap":"第8条","key":"违约责任"}}

查询："XX政策文件第3章关于申请条件的规定"
输出：{{"doc":"XX政策文件","chap":"第3章","key":"申请条件"}}

查询："请查看签证申请政策1.2.3节关于材料要求的内容"
输出：{{"doc":"签证申请政策","chap":"1.2.3节","key":"材料要求"}}

查询："设备操作手册中关于维护保养的步骤说明"
输出：{{"doc":"设备操作手册","chap":null,"key":"维护保养"}}

查询："年度报表中关于营收数据的统计"
输出：{{"doc":"年度报表","chap":null,"key":"营收数据"}}

查询："{query}"
输出："""

        try:
            raw_response = self.llm.generate(
                prompt=prompt,
                model=model_config.SMALL_MODEL
            )
            raw_response = raw_response.strip() if raw_response else ""

            # 解析 LLM 响应
            llm_doc, llm_chap, llm_key = self._parse_reference_response(raw_response)

            # 使用 LLM 结果，但保留验证
            if llm_doc:
                doc_ref = llm_doc
            if llm_chap:
                chap_ref = llm_chap
            if llm_key:
                key_ref = llm_key

        except Exception:
            pass

        # 后处理清理（确保最终结果干净）
        doc_ref, chap_ref, key_ref = self._post_clean(doc_ref, chap_ref, key_ref)

        return doc_ref, chap_ref, key_ref

    def _parse_keyword_response(self, raw_response: str) -> Optional[str]:
        """解析 LLM 返回的关键词"""
        match = re.search(r'\{[\s\S]*\}', raw_response or '')
        if not match:
            return None
        try:
            data = json_lib.loads(match.group())
            key = data.get('key') or data.get('keyword_reference')
            if key and key != "null":
                # 清理
                key = re.sub(r'^[关于按照依据]+', '', key)
                key = re.sub(r'的(规定|条款|要求|内容|说明|标准|原则|责任)$', '', key)
                if key.endswith('条款') and len(key) > 2:
                    key = key[:-2]
                key = key.strip()
                return key if key else None
        except json_lib.JSONDecodeError:
            pass
        return None

    def _parse_reference_response(self, raw_response: str) -> tuple:
        """解析 LLM 返回的引用信息 JSON"""
        # 提取 JSON
        match = re.search(r'\{[\s\S]*\}', raw_response or '')
        if not match:
            return None, None, None

        try:
            data = json_lib.loads(match.group())
            doc_ref = data.get('doc') or data.get('document_reference')
            chap_ref = data.get('chap') or data.get('chapter_reference')
            key_ref = data.get('key') or data.get('keyword_reference')

            # 清理 null 值
            doc_ref = doc_ref if doc_ref and doc_ref != "null" else None
            chap_ref = chap_ref if chap_ref and chap_ref != "null" else None
            key_ref = key_ref if key_ref and key_ref != "null" else None

            return doc_ref, chap_ref, key_ref
        except json_lib.JSONDecodeError:
            return None, None, None

    def _parse_routing_response(self, raw_response: str) -> tuple:
        """解析 LLM 返回的路由分类 JSON"""
        json_text = self._extract_json(raw_response)

        try:
            data = json_lib.loads(json_text)

            doc_type = data.get("doc_type", "").lower().strip()
            confidence = data.get("confidence", "low").lower().strip()
            reason = data.get("reason", "").strip()

            # Validate doc_type
            if doc_type not in DOCUMENT_TYPES:
                doc_type = self._map_doc_type(doc_type)

            # Validate confidence
            if confidence not in ["high", "medium", "low"]:
                confidence = "medium"

            # Truncate reason if too long
            if len(reason) > 50:
                reason = reason[:47] + "..."

            return doc_type, confidence, reason

        except Exception:
            return self._fallback_parse(raw_response)

    def _post_clean(self, doc_ref: Optional[str], chap_ref: Optional[str], key_ref: Optional[str]) -> tuple:
        """后处理清理引用"""
        # 清理 keyword_reference
        if key_ref:
            key = key_ref

            # 移除"的规定"、"的条款"等后缀（先处理带"的"的后缀）
            key = re.sub(r'的(规定|条款|要求|内容|说明|标准|原则|责任)$', '', key)

            # 移除"条款"后缀（如"违约责任条款" -> "违约责任"）
            # 但要确保前面至少还有2个字符
            if key.endswith('条款') and len(key) > 2:
                key = key[:-2]

            # 移除"关于"、"按照"、"依据"前缀
            key = re.sub(r'^[关于按照依据]+', '', key)

            # 清理首尾空格
            key = key.strip()

            # 如果清理后为空，设为 None
            key_ref = key if key else None

        # 清理 document_reference
        if doc_ref:
            doc = re.sub(r'^[请查看查阅]+', '', doc_ref)
            doc = doc.strip()
            doc_ref = doc if doc else None

        return doc_ref, chap_ref, key_ref

    def route_with_retry(self, query: str, max_retries: int = 2) -> LLMRouteDecision:
        """
        Route a query with retry on failure.

        Args:
            query: The query string to route
            max_retries: Maximum number of retry attempts

        Returns:
            LLMRouteDecision containing the routing decision
        """
        decision = self.route(query)

        # Retry if failed or returned unknown
        for attempt in range(max_retries):
            if decision.error is None and decision.doc_type != "unknown":
                break

            # Wait before retry (exponential backoff)
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))

            decision = self.route(query)

        return decision

    def _extract_json(self, text: str) -> str:
        """
        Extract JSON from text that may contain other content.

        Args:
            text: Raw text that may contain JSON

        Returns:
            Extracted JSON string
        """
        # Try to find JSON block
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            return json_match.group()

        # Return original text if no JSON found
        return text

    def _map_doc_type(self, doc_type: str) -> str:
        """
        Map common variations of document types to standard types.

        Args:
            doc_type: Input doc type string

        Returns:
            Mapped standard doc type or "unknown"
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

        return "unknown"

    def _build_where_filter(
        self,
        doc_ref: Optional[str],
        chapter_ref: Optional[str],
        keyword_ref: Optional[str]
    ) -> Optional[Dict]:
        """构建 ChromaDB where 过滤器"""
        conditions = []

        if doc_ref:
            conditions.append({"source": {"$contains": doc_ref}})

        if chapter_ref:
            conditions.append({"heading": {"$contains": chapter_ref}})

        if keyword_ref:
            conditions.append({"heading": {"$contains": keyword_ref}})

        if len(conditions) == 1:
            return conditions[0]
        elif len(conditions) > 1:
            return {"$and": conditions}
        return None

    def _build_graded_where_filters(
        self,
        doc_ref: Optional[str],
        chapter_ref: Optional[str],
        keyword_ref: Optional[str]
    ) -> List[Tuple[int, Dict]]:
        """
        构建分级 where 过滤器列表，支持逐级回退匹配

        返回格式: [(level, where_filter), ...]
        level 越大越严格，从 1 开始

        匹配优先级: doc_ref > chapter_ref > keyword_ref
        - level 1: 仅 doc_ref
        - level 2: doc_ref + chapter_ref
        - level 3: doc_ref + chapter_ref + keyword_ref (最严格)
        """
        filters = []

        # Level 1: 仅文档引用 (最宽松)
        if doc_ref:
            filters.append((1, {"source": {"$contains": doc_ref}}))

        # Level 2: 文档引用 + 章节引用
        if doc_ref and chapter_ref:
            filters.append((2, {"$and": [
                {"source": {"$contains": doc_ref}},
                {"heading": {"$contains": chapter_ref}}
            ]}))

        # Level 3: 文档引用 + 章节引用 + 关键词引用 (最严格)
        if doc_ref and chapter_ref and keyword_ref:
            filters.append((3, {"$and": [
                {"source": {"$contains": doc_ref}},
                {"heading": {"$contains": chapter_ref}},
                {"heading": {"$contains": keyword_ref}}
            ]}))

        # Level 4: 仅关键词引用 (当没有 doc_ref 时)
        if not doc_ref and keyword_ref:
            filters.append((1, {"heading": {"$contains": keyword_ref}}))

        # Level 5: 仅章节引用 (当没有 doc_ref 和 keyword_ref 时)
        if not doc_ref and not keyword_ref and chapter_ref:
            filters.append((1, {"heading": {"$contains": chapter_ref}}))

        return filters

    # =============================================================================
    # 增强型过滤器 - 多种匹配变体
    # =============================================================================

    # 中文数字到阿拉伯数字的映射
    ZH_TO_ARABIC = {
        '零': '0', '一': '1', '二': '2', '三': '3', '四': '4',
        '五': '5', '六': '6', '七': '7', '八': '8', '九': '9',
        '十': '10', '百': '100', '千': '1000',
        '０': '0', '１': '1', '２': '2', '３': '3', '４': '4',
        '５': '5', '６': '6', '７': '7', '８': '8', '９': '9',
    }

    # 阿拉伯数字到中文数字的映射
    ARABIC_TO_ZH = {
        '0': '零', '1': '一', '2': '二', '3': '三', '4': '四',
        '5': '五', '6': '六', '7': '七', '8': '八', '9': '九',
    }

    def _extract_number_in_text(self, text: str) -> Optional[str]:
        """
        从文本中提取纯数字部分

        Args:
            text: 包含数字的文本，如 "第3章" 或 "第三章"

        Returns:
            提取出的数字字符串，如 "3" 或 "10"
        """
        if not text:
            return None

        result = []
        i = 0
        while i < len(text):
            char = text[i]
            if char in self.ZH_TO_ARABIC:
                result.append(self.ZH_TO_ARABIC[char])
                i += 1
            elif char == '十' and i > 0:
                # 处理 "十几" 的情况
                if result and result[-1].isdigit():
                    num = int(result[-1]) * 10
                    result[-1] = str(num)
                else:
                    result.append('10')
                i += 1
            elif char == '第':
                i += 1
            elif char.isdigit():
                result.append(char)
                i += 1
            else:
                i += 1

        if result:
            return ''.join(result)
        return None

    def _convert_arabic_to_chinese_number(self, number_str: str) -> str:
        """
        将阿拉伯数字字符串转换为中文数字

        Args:
            number_str: 阿拉伯数字字符串，如 "3" 或 "10"

        Returns:
            中文数字字符串，如 "三" 或 "十"
        """
        if not number_str:
            return ""

        result = []
        for char in number_str:
            if char in self.ARABIC_TO_ZH:
                result.append(self.ARABIC_TO_ZH[char])
            else:
                result.append(char)

        return ''.join(result)

    def _generate_chinese_numerals(self, text: str) -> List[str]:
        """
        生成文本中数字的中文数字版本

        Args:
            text: 包含数字的文本，如 "第3章" 或 "第三章"

        Returns:
            中文数字版本列表，如 ["第3章", "第三章"]
        """
        if not text:
            return []

        import re

        # 检测文本中是否包含阿拉伯数字
        has_arabic = bool(re.search(r'\d', text))
        # 检测文本中是否包含中文数字
        has_chinese = bool(re.search(r'[一二三四五六七八九十零百千]', text))

        if not has_arabic and not has_chinese:
            return [text]

        variants = [text]  # 原始版本

        if has_arabic:
            # 将阿拉伯数字转换为中文数字
            chinese_version = text
            # 替换数字为中文数字
            for arabic, chinese in self.ARABIC_TO_ZH.items():
                chinese_version = chinese_version.replace(arabic, chinese)
            # 特殊处理 "十" 的情况
            chinese_version = re.sub(r'一零', '十', chinese_version)
            if chinese_version != text:
                variants.append(chinese_version)

        if has_chinese:
            # 将中文数字转换为阿拉伯数字
            arabic_version = text
            for chinese, arabic in self.ZH_TO_ARABIC.items():
                if chinese != '十':  # 十需要特殊处理
                    arabic_version = arabic_version.replace(chinese, arabic)
            # 特殊处理 "十" 的转换 (十在中文中表示10)
            # 但单独"十"需要特殊处理
            arabic_version = re.sub(r'(?<!\d)十(?!\d)', '10', arabic_version)
            # 清理多余的前导零
            arabic_version = re.sub(r'0+(\d)', r'\1', arabic_version)
            if arabic_version != text:
                variants.append(arabic_version)

        return list(set(variants))  # 去重

    def _generate_filter_variations(
        self,
        doc_ref: Optional[str],
        chapter_ref: Optional[str],
        keyword_ref: Optional[str]
    ) -> List[Tuple[int, str, Dict]]:
        """
        生成过滤器的多种变体，支持不同的匹配策略

        返回格式: [(level, variation_type, where_filter), ...]
        variation_type: 'exact', 'number_converted', 'partial', 'relaxed'

        匹配策略优先级:
        1. exact: 精确匹配 (原始提取)
        2. number_converted: 数字格式转换 (第3章 -> 第3章 or 第三章)
        3. partial: 部分匹配 (长关键词截取)
        4. relaxed: 宽松匹配 (只匹配核心词)
        """
        variations = []

        # 策略1: 精确匹配 (原始提取)
        exact_filters = self._build_graded_where_filters(doc_ref, chapter_ref, keyword_ref)
        for level, f in exact_filters:
            variations.append((level, 'exact', f))

        # 策略2: 数字格式转换
        # 例如: "第3章" -> 同时尝试 "第3章" 和 "第三章"
        if chapter_ref:
            # 生成章节引用的多种数字格式变体
            chapter_variants = self._generate_chinese_numerals(chapter_ref)
            if len(chapter_variants) > 1:
                # 有多种格式，生成转换后的过滤器
                for variant in chapter_variants:
                    if variant == chapter_ref:
                        continue  # 跳过原始版本，已经在 exact 中

                    if doc_ref and keyword_ref:
                        # doc + chapter(variant) + key
                        filters_with_converted = [
                            (2, {"$and": [
                                {"source": {"$contains": doc_ref}},
                                {"heading": {"$contains": variant}}
                            ]}),
                            (3, {"$and": [
                                {"source": {"$contains": doc_ref}},
                                {"heading": {"$contains": variant}},
                                {"heading": {"$contains": keyword_ref}}
                            ]}),
                        ]
                        for level, f in filters_with_converted:
                            variations.append((level + 10, 'number_converted', f))
                    elif doc_ref:
                        # doc + chapter(variant)
                        filters_with_converted = [
                            (2, {"$and": [
                                {"source": {"$contains": doc_ref}},
                                {"heading": {"$contains": variant}}
                            ]}),
                        ]
                        for level, f in filters_with_converted:
                            variations.append((level + 10, 'number_converted', f))

        # 策略3: 部分匹配 - 截取关键词的前缀部分
        if keyword_ref and len(keyword_ref) > 4:
            # 提取关键词的核心概念 (去掉常见的"的规定"、"的条款"等后缀)
            import re
            partial_key = re.sub(r'的(规定|条款|要求|内容|说明|标准|原则|责任|流程)$', '', keyword_ref)
            if partial_key and len(partial_key) >= 2:
                if doc_ref:
                    partial_filter = {"$and": [
                        {"source": {"$contains": doc_ref}},
                        {"heading": {"$contains": partial_key}}
                    ]}
                    variations.append((2, 'partial', partial_filter))
                else:
                    variations.append((1, 'partial', {"heading": {"$contains": partial_key}}))

        # 策略4: 宽松匹配 - 只保留最核心的词
        core_keywords = ['申请', '条件', '规定', '标准', '流程', '责任', '材料', '条件']
        if keyword_ref:
            # 检查关键词是否包含核心词
            for core in core_keywords:
                if core in keyword_ref:
                    relaxed_filter = {"heading": {"$contains": core}}
                    variations.append((1, 'relaxed', relaxed_filter))
                    break

        # 策略5: 章节引用降级 - 只用 source 过滤
        if doc_ref and chapter_ref and not keyword_ref:
            relaxed_filter = {"source": {"$contains": doc_ref}}
            variations.append((1, 'relaxed', relaxed_filter))

        return variations

    def _build_enhanced_graded_filters(
        self,
        doc_ref: Optional[str],
        chapter_ref: Optional[str],
        keyword_ref: Optional[str]
    ) -> List[Tuple[int, str, Dict]]:
        """
        构建增强型分级过滤器，包含多种匹配变体

        返回格式: [(priority, (level, variation_type, where_filter)), ...]
        priority 用于排序 (越小越先尝试)
        """
        variations = self._generate_filter_variations(doc_ref, chapter_ref, keyword_ref)

        # 定义优先级: variation_type 优先级 + level 优先级
        type_priority = {
            'exact': 0,           # 精确匹配优先
            'number_converted': 100,  # 数字转换次之
            'partial': 200,       # 部分匹配再次
            'relaxed': 300,       # 宽松匹配最后
        }

        # 排序: 先按 variation_type 优先级，再按 level 优先级
        prioritized = []
        for level, var_type, f in variations:
            priority = type_priority.get(var_type, 999) + (100 - level)  # level 越高越优先
            prioritized.append((priority, (level, var_type, f)))

        prioritized.sort(key=lambda x: x[0])
        return prioritized

    def _fallback_parse(self, raw_response: str) -> tuple:
        """
        Fallback parsing when JSON parsing fails.

        Args:
            raw_response: Raw LLM response

        Returns:
            Tuple of (doc_type, confidence, reason)
        """
        response_lower = raw_response.lower()

        # Try to find document type
        doc_type = "unknown"
        for dt in DOCUMENT_TYPES:
            if dt in response_lower:
                doc_type = dt
                break

        # Try to find confidence
        confidence = "medium"
        if "高" in raw_response or "high" in response_lower:
            confidence = "high"
        elif "低" in raw_response or "不确定" in raw_response or "low" in response_lower:
            confidence = "low"

        # Extract reason (everything before common delimiters)
        reason = raw_response
        for delimiter in ["\n", "```", "JSON"]:
            if delimiter in reason:
                reason = reason.split(delimiter)[0]

        reason = reason.strip()[:50] if reason else "解析失败"

        return doc_type, confidence, reason

    def batch_route(self, queries: List[str]) -> List[LLMRouteDecision]:
        """
        Route multiple queries.

        Args:
            queries: List of query strings

        Returns:
            List of LLMRouteDecision objects
        """
        return [self.route(query) for query in queries]

    def get_routing_stats(self, queries: List[str]) -> Dict[str, Any]:
        """
        Get routing statistics for a list of queries.

        Args:
            queries: List of queries to analyze

        Returns:
            Dictionary containing routing statistics
        """
        decisions = self.batch_route(queries)

        stats = {
            "total_queries": len(queries),
            "by_doc_type": {},
            "by_confidence": {},
            "avg_generation_time_ms": 0.0,
            "errors": 0,
        }

        confidence_counts: Dict[str, int] = {}
        doc_type_counts: Dict[str, int] = {}
        total_time = 0.0
        errors = 0

        for decision in decisions:
            # Count by doc type
            doc_type = decision.doc_type
            doc_type_counts[doc_type] = doc_type_counts.get(doc_type, 0) + 1

            # Count by confidence
            confidence = decision.confidence
            confidence_counts[confidence] = confidence_counts.get(confidence, 0) + 1

            # Accumulate time
            total_time += decision.generation_time_ms

            # Count errors
            if decision.error:
                errors += 1

        stats["by_doc_type"] = doc_type_counts
        stats["by_confidence"] = confidence_counts
        stats["avg_generation_time_ms"] = total_time / len(queries) if queries else 0.0
        stats["errors"] = errors

        return stats


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "LLMRouter",
    "LLMRouteDecision",
    "DOCUMENT_TYPES",
    "ROUTING_PROMPT_TEMPLATE",
]

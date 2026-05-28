# retrieval/hyde.py
import time
from typing import Dict, Any
from models.llm import LLMClient
from config import model_config, rag_config


class HyDE:
    """HyDE (Hypothetical Document Embeddings) for query expansion."""

    def __init__(self):
        self.llm = LLMClient()

    def classify_query_type(self, query: str) -> str:
        """Classify whether the query is reasoning-type or factual-type.

        Args:
            query: The user query.

        Returns:
            'reasoning' for questions requiring analysis/reasoning,
            'factual' for questions asking about specific facts.
        """
        strategy = getattr(rag_config, 'HYDE_STRATEGY', 'v1')

        if strategy == 'v2':
            return self._classify_query_type_v2(query)
        else:
            return self._classify_query_type_v1(query)

    def classify_query_type_with_trace(self, query: str) -> Dict[str, Any]:
        """Classify query type with detailed trace information.

        Args:
            query: The user query.

        Returns:
            Dictionary containing:
            - classification: str - 'reasoning' or 'factual'
            - trace: Dict - detailed metadata about the classification
        """
        strategy = getattr(rag_config, 'HYDE_STRATEGY', 'v1')

        if strategy == 'v2':
            return self._classify_query_type_v2_with_trace(query)
        else:
            return self._classify_query_type_v1_with_trace(query)

    def _classify_query_type_v1(self, query: str) -> str:
        """V1: Classify query type using basic prompt.

        Args:
            query: The user query.

        Returns:
            'reasoning' or 'factual'
        """
        prompt = f"""判断以下问题属于哪种类型：
- 事实类：询问具体数值、名称、日期、定义、操作方法等可从文档直接提取的信息
- 推理类：询问原因分析、方案比较、风险评估、趋势预测、为什么、有什么影响等需要综合推理的问题

问题：{query}

类型（直接输出"事实类"或"推理类"）："""

        try:
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL)
            response = response.strip()
            if "推理" in response:
                return "reasoning"
            return "factual"
        except Exception:
            return "factual"

    def _classify_query_type_v1_with_trace(self, query: str) -> Dict[str, Any]:
        """V1: Classify query type using basic prompt with trace.

        Args:
            query: The user query.

        Returns:
            Dictionary with classification result and trace info.
        """
        prompt = f"""判断以下问题属于哪种类型：
- 事实类：询问具体数值、名称、日期、定义、操作方法等可从文档直接提取的信息
- 推理类：询问原因分析、方案比较、风险评估、趋势预测、为什么、有什么影响等需要综合推理的问题

问题：{query}

类型（直接输出"事实类"或"推理类"）："""

        start_time = time.perf_counter()
        raw_response = None
        error = None

        try:
            raw_response = self.llm.generate(prompt, model=model_config.SMALL_MODEL)
            raw_response = raw_response.strip()
        except Exception as e:
            error = str(e)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # 解析分类结果
        classification = "factual"
        if raw_response and "推理" in raw_response:
            classification = "reasoning"

        trace = {
            "query": query,
            "strategy_version": "v1",
            "prompt": prompt,
            "raw_llm_response": raw_response,
            "classification_result": classification,
            "generation_time_ms": elapsed_ms,
            "error": error
        }

        return {
            "classification": classification,
            "trace": trace
        }

    def _classify_query_type_v2(self, query: str) -> str:
        """V2: Classify query type using enhanced prompt with examples.

        Args:
            query: The user query.

        Returns:
            'reasoning' or 'factual'
        """
        prompt = f"""你是一个问题分类器。请判断以下问题属于哪种类型：

【事实类问题】- 询问具体数值、名称、日期、定义、操作方法等可从文档直接提取的信息
  示例：什么是RAG？中国的首都是哪里？如何安装Python？
  示例：某个函数的参数是什么？某公司的营收是多少？

【推理类问题】- 询问原因分析、方案比较、风险评估、趋势预测、为什么、有什么影响等需要综合推理的问题
  示例：为什么太阳会发光？通货膨胀对普通人有什么影响？
  示例：两种技术方案的优缺点是什么？某个决策可能带来什么后果？

请判断以下问题：

问题：{query}

类型（只输出"事实类"或"推理类"，不要输出其他内容）："""

        try:
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL)
            response = response.strip()
            if "推理" in response:
                return "reasoning"
            return "factual"
        except Exception:
            return "factual"

    def _classify_query_type_v2_with_trace(self, query: str) -> Dict[str, Any]:
        """V2: Classify query type using enhanced prompt with trace.

        Args:
            query: The user query.

        Returns:
            Dictionary with classification result and trace info.
        """
        prompt = f"""你是一个问题分类器。请判断以下问题属于哪种类型：

【事实类问题】- 询问具体数值、名称、日期、定义、操作方法等可从文档直接提取的信息
  示例：什么是RAG？中国的首都是哪里？如何安装Python？
  示例：某个函数的参数是什么？某公司的营收是多少？

【推理类问题】- 询问原因分析、方案比较、风险评估、趋势预测、为什么、有什么影响等需要综合推理的问题
  示例：为什么太阳会发光？通货膨胀对普通人有什么影响？
  示例：两种技术方案的优缺点是什么？某个决策可能带来什么后果？

请判断以下问题：

问题：{query}

类型（只输出"事实类"或"推理类"，不要输出其他内容）："""

        start_time = time.perf_counter()
        raw_response = None
        error = None

        try:
            raw_response = self.llm.generate(prompt, model=model_config.SMALL_MODEL)
            raw_response = raw_response.strip()
        except Exception as e:
            error = str(e)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # 解析分类结果
        classification = "factual"
        if raw_response and "推理" in raw_response:
            classification = "reasoning"

        trace = {
            "query": query,
            "strategy_version": "v2",
            "prompt": prompt,
            "raw_llm_response": raw_response,
            "classification_result": classification,
            "generation_time_ms": elapsed_ms,
            "error": error
        }

        return {
            "classification": classification,
            "trace": trace
        }

    def generate_hypothetical_doc(self, query: str) -> str:
        """Generate a hypothetical document for the query.

        Args:
            query: The user query.

        Returns:
            Hypothetical document text.
        """
        strategy = getattr(rag_config, 'HYDE_STRATEGY', 'v1')

        if strategy == 'v2':
            return self._generate_hypothetical_doc_v2(query)
        else:
            return self._generate_hypothetical_doc_v1(query)

    def _generate_hypothetical_doc_v1(self, query: str) -> str:
        """V1: Generate hypothetical document using basic prompt.

        Args:
            query: The user query.

        Returns:
            Hypothetical document text.
        """
        # 改进的中文 prompt，避免英文导致的语义偏移
        prompt = f"""你是一个文档生成器。请根据以下问题生成一个假设性的文档片段。

这个假设性文档应该包含可能回答该问题的合理信息。

问题：{query}

假设性文档（直接输出文档内容）："""
        try:
            return self.llm.generate(prompt, model=model_config.SMALL_MODEL)
        except Exception:
            return query

    def _generate_hypothetical_doc_v2(self, query: str) -> str:
        """V2: Generate hypothetical document using enhanced prompt with structure guidance.

        This version explicitly instructs the LLM to retain technical terms, model names,
        configuration names, and other key concepts from the original query.

        Args:
            query: The user query.

        Returns:
            Hypothetical document text.
        """
        prompt = f"""你是一个技术文档写作助手。请根据以下问题生成一段假设性的技术文档。

【关键要求】
1. 必须保留并使用问题中提到的所有专业术语、模型名、配置名等关键词
2. 以这些关键词为核心，扩展描述相关的技术原理
3. 使用专业的技术文档风格，可以包含结构化表述（标题、列表）
4. 不要生成与这些关键词无关的内容
5. 只描述技术原理/流程/机制，不给出具体的配置值或答案

问题：{query}

假设性文档（直接输出文档内容，不要有其他说明）："""

        try:
            result = self.llm.generate(prompt, model=model_config.SMALL_MODEL)
            return result if result else query
        except Exception:
            return query

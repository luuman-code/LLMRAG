# retrieval/query_rewrite.py
import time
import re
from typing import List, Dict, Any
from models.llm import LLMClient
from config import model_config, rag_config


class QueryRewrite:
    """Rewrite query into multiple variants for multi-retrieval.

    生成多种类型的变体以提高检索召回率：
    1. 核心简洁变体 - 去除干扰前缀，保留核心实体
    2. 关键词连续变体 - 利于BM25等关键词检索
    3. 同义扩展变体 - 使用同义词/概念扩展增加召回
    """

    # 常见同义词映射（通用）
    COMMON_SYNONYMS = {
        "向量模型": ["Embedding模型", "嵌入模型", "embedding"],
        "Embedding模型": ["向量模型", "嵌入模型", "embedding"],
        "架构": ["架构设计", "系统架构", "技术架构"],
        "系统": ["项目", "产品", "系统"],
        "使用": ["采用", "用到"],
        "什么": ["哪个", "哪类", "哪些"],
        "检索": ["搜索", "查找", "查询"],
        "模型": ["model", "算法"],
        "精排": ["细排", "最终排序", "Listwise排序"],
        "粗排": ["初排", "初步排序", "Coarse排序"],
        "排序": ["rank", "排序策略"],
        "触发": ["触发条件", "启动", "激活"],
    }

    # 技术术语（保持原样）
    TECH_TERMS = {
        "BM25", "RRF", "HyDE", "Listwise", "Pointwise", "Pairwise",
        "CHUNK_SIZE", "CHUNK_OVERLAP", "AUTO_HYDE_ENABLED",
        "RRF_K", "bge-reranker-base", "bge-large-zh-v1.5",
        "Embedding", "RAGPipeline", "AnswerGenerator", "FineRanker",
        "CoarseRanker", "MultiRetriever", "SupplementRetriever",
        "Dense", "Sparse", "Cohen's d", "置信区间",
    }

    def __init__(self):
        self.llm = LLMClient()

    @property
    def num_variants(self) -> int:
        """每次使用时从配置读取，支持 A/B 测试动态切换"""
        return getattr(rag_config, 'NUM_QUERY_VARIANTS', 2)

    def _extract_core_entity(self, query: str) -> str:
        """提取查询中的核心实体词（名词短语）- 优化版，处理复杂问句"""
        # 预处理：先提取所有技术术语
        tech_terms_found = []
        for term in self.TECH_TERMS:
            if term.lower() in query.lower():
                tech_terms_found.append(term)

        # 去除常见干扰前缀（只处理明确的前缀模式）
        prefix_patterns = [
            r'^请问',
            r'^我想知道',
            r'^问一下',
            r'^请问\s*',
        ]
        cleaned = query
        for pattern in prefix_patterns:
            cleaned = re.sub(pattern, '', cleaned)

        # 去除"XX项目的"等明确前缀
        cleaned = re.sub(r'^.{0,6}项目的', '', cleaned)
        cleaned = re.sub(r'^.{0,6}系统的', '', cleaned)
        cleaned = re.sub(r'^.{0,6}产品的', '', cleaned)

        # 去除问号及之后的内容
        if '？' in cleaned:
            cleaned = cleaned.split('？')[0]
        if '?' in cleaned:
            cleaned = cleaned.split('?')[0]

        # 去除结尾的"是什么"等（保留主语）
        cleaned = re.sub(r'的是什么$', '', cleaned)
        cleaned = re.sub(r'是啥$', '', cleaned)

        # 去除"的"字开头
        cleaned = re.sub(r'^的+', '', cleaned)

        result = cleaned.strip() if cleaned.strip() else query

        # 如果核心实体过长或为空，尝试提取关键概念
        if len(result) > 30 or not result:
            # 提取连续的技术术语和关键名词
            words = result.split()
            key_words = []
            for w in words:
                # 保留技术术语和较长的词
                if any(term.lower() in w.lower() for term in self.TECH_TERMS):
                    key_words.append(w)
                elif len(w) >= 3:
                    key_words.append(w)
            if key_words:
                result = ' '.join(key_words[:5])  # 最多保留5个词

        return result

    def _get_synonyms_for_query(self, query: str) -> Dict[str, List[str]]:
        """根据查询内容匹配可能的同义词"""
        synonyms = {}
        query_lower = query.lower()
        for key, values in self.COMMON_SYNONYMS.items():
            if key.lower() in query_lower:
                synonyms[key] = values
        return synonyms

    def _generate_rewrite_prompt(self, query: str) -> str:
        """生成重写prompt - 通用策略，支持多种检索机制"""
        core_entity = self._extract_core_entity(query)
        synonyms = self._get_synonyms_for_query(query)

        # 构建同义词提示
        synonym_hint = ""
        if synonyms:
            synonym_lines = [f"- {k}: {', '.join(v)}" for k, v in synonyms.items()]
            synonym_hint = "\n## 参考同义词（可选使用）\n" + "\n".join(synonym_lines)

        prompt = f"""将问题改写为 {self.num_variants} 个检索友好的版本。

## 核心实体
{core_entity}
{synonym_hint}

## 改写规则

### 版本1：简洁核心式
- 提取问题的核心概念，去除冗余修饰
- 保留关键实体（如技术术语、专有名词）
- 简洁表达，不超过15个字
- 示例："XX项目的向量模型是什么" → "向量模型"

### 版本2：关键词连续式
- 提取关键词组合，保持概念连贯
- 利于BM25等稀疏检索
- 示例："系统的架构是怎样的" → "系统架构设计"

### 版本3：同义扩展式
- 使用同义词替换核心概念
- 增加检索召回
- 示例："向量模型" → "Embedding模型"

## 待改写问题
{query}

## 输出要求
每行一个改写版本，仅输出改写结果，不要其他内容。"""

        return prompt

    def _post_process_variant(self, variant: str) -> str:
        """后处理变体文本"""
        # 去除"版本1："、"版本2："、"类型1："等编号前缀
        variant = re.sub(r'^[版本类型]+[1-9][、.::：]*\s*', '', variant)
        # 去除编号前缀（纯数字+标点）
        variant = re.sub(r'^[1-9][、.、]\s*', '', variant)
        # 去除前后标点和空格
        variant = variant.strip('。！？.?!,，:： \t')
        return variant

    def rewrite(self, query: str) -> List[str]:
        """Rewrite a query into multiple variants.

        Args:
            query: Original query string.

        Returns:
            List of query variant strings.
        """
        prompt = self._generate_rewrite_prompt(query)

        start_time = time.perf_counter()
        try:
            response = self.llm.generate(prompt, model=model_config.LARGE_MODEL)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            variants = [v.strip() for v in response.split('\n') if v.strip()]
            # 过滤prompt残留（只匹配prompt中明确的section标题）
            filter_keywords = ['## ', '原问题', '改写', '规则', '类型', '核心实体', '待改写', '输出', '参考同义词']
            variants = [v for v in variants if not any(
                v.startswith(kw) for kw in filter_keywords
            )]
            # 后处理每个变体
            variants = [self._post_process_variant(v) for v in variants]
            # 过滤空字符串和太短的
            variants = [v for v in variants if v and len(v) > 1]

            return variants[:self.num_variants] if variants else [query]
        except Exception:
            return [query]

    def rewrite_with_trace(self, query: str) -> Dict[str, Any]:
        """Rewrite a query with detailed trace information.

        Args:
            query: Original query string.

        Returns:
            Dictionary containing:
            - variants: List of query variant strings
            - trace: Dictionary with metadata about the rewrite process
        """
        prompt = self._generate_rewrite_prompt(query)

        start_time = time.perf_counter()
        raw_response = None
        variants = []
        error = None

        try:
            raw_response = self.llm.generate(prompt, model=model_config.LARGE_MODEL)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            variants = [v.strip() for v in raw_response.split('\n') if v.strip()]
            # 过滤prompt残留（只匹配prompt中明确的section标题）
            filter_keywords = ['## ', '原问题', '改写', '规则', '类型', '核心实体', '待改写', '输出', '参考同义词']
            variants = [v for v in variants if not any(
                v.startswith(kw) for kw in filter_keywords
            )]
            # 后处理每个变体
            variants = [self._post_process_variant(v) for v in variants]
            # 过滤空字符串和太短的
            variants = [v for v in variants if v and len(v) > 1]

            variants = variants[:self.num_variants] if variants else [query]
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            error = str(e)
            variants = [query]

        # 构建变体来源追踪
        variant_sources = []
        variant_types = ['简洁核心式', '关键词连续式', '同义词扩展式']

        for i, variant in enumerate(variants):
            source = {
                "index": i,
                "text": variant,
                "source": "llm_generation",
                "variant_type": variant_types[i] if i < len(variant_types) else "unknown",
                "generation_time_ms": elapsed_ms if i == 0 else None,
                "raw_response": raw_response if i == 0 else None,
                "prompt": prompt,
                "is_original": False
            }
            variant_sources.append(source)

        trace = {
            "original_query": query,
            "core_entity": self._extract_core_entity(query),
            "synonyms_found": self._get_synonyms_for_query(query),
            "num_variants_requested": self.num_variants,
            "num_variants_returned": len(variants),
            "total_generation_time_ms": elapsed_ms,
            "error": error,
            "variant_sources": variant_sources
        }

        return {
            "variants": variants,
            "trace": trace
        }

# retrieval/fine_ranker.py
import re
import math
from typing import List, Dict, Any
from collections import Counter
from models.llm import LLMClient
from config import model_config, rag_config


class FineRanker:
    """Fine ranking with weighted hybrid approach using 3B model.

    Combines keyword-based ranking with LLM Listwise ranking:
    - Keyword权重 (α): 0.5
    - LLM权重 (1-α): 0.5

    This improves answer recall by giving more weight to keyword matching.
    """

    # 加权混合的 keyword 权重
    KEYWORD_ALPHA = 0.5

    def __init__(self):
        self.llm = LLMClient()

    def rank(self, query: str, documents: List[dict]) -> List[Dict]:
        """Rank documents using weighted hybrid approach.

        Combines:
        - Keyword-based ranking (TF-IDF style)
        - LLM Listwise ranking

        Args:
            query: Query string.
            documents: List of documents with 'content' key.

        Returns:
            List of dicts with content, score (3/2/1/0), and has_answer (Y/N).
        """
        if not documents:
            return []

        # 准备文档内容（截断过长内容）
        doc_contents = []
        for i, doc in enumerate(documents):
            content = doc['content'][:600] if len(doc['content']) > 600 else doc['content']
            doc_contents.append({
                'index': i,
                'content': content,
                'original': doc
            })

        # Step 1: Keyword 排名
        keyword_scores, keyword_ranks = self._compute_keyword_scores_and_ranking(query, doc_contents)

        # Step 2: LLM Listwise 排名
        ranking_order = self._listwise_rank(query, doc_contents)

        # 将排名列表转换为文档索引到排名的映射
        llm_ranks_dict = {}
        for rank_pos, doc_info in enumerate(ranking_order, 1):
            doc_idx = doc_info['index']
            llm_ranks_dict[doc_idx] = rank_pos

        # Step 3: 加权混合
        hybrid_scores = self._compute_hybrid_scores(
            keyword_scores, keyword_ranks,
            llm_ranks_dict, len(doc_contents),
            alpha=self.KEYWORD_ALPHA
        )

        # 按混合分数排序
        sorted_indices = sorted(range(len(doc_contents)),
                               key=lambda i: hybrid_scores.get(i, 0.0), reverse=True)

        # 分析文档内容是否包含答案
        answer_presence = self._analyze_answer_presence(query, doc_contents)

        # 转换为结果格式
        results = []
        for rank_pos, idx in enumerate(sorted_indices, 1):
            doc_info = doc_contents[idx]
            original = doc_info['original']

            # 计算归一化的 relevance_score (0-3)
            top_score = hybrid_scores.get(sorted_indices[0], 1.0)
            current_score = hybrid_scores.get(idx, 0.0)
            score = (current_score / top_score * 3) if top_score > 0 else 0.0

            # 使用实际的内容分析结果来判断 has_answer
            has_answer = answer_presence.get(idx, False)

            kw_rank = keyword_ranks.get(idx, 0)
            llm_rank_val = llm_ranks_dict.get(idx, 0)

            results.append({
                "content": original['content'],
                "metadata": original.get('metadata', {}),
                "relevance_score": round(score, 2),
                "has_answer": "Y" if has_answer else "N",
                "reasoning": f"混合排名: {rank_pos} (KW排名:{kw_rank}, LLM排名:{llm_rank_val})"
            })

        return results

    def rank_with_trace(self, query: str, documents: List[dict]) -> Dict[str, Any]:
        """Rank documents with full trace logging for debugging.

        Uses weighted hybrid approach combining keyword and LLM rankings.

        Args:
            query: Query string.
            documents: List of documents with 'content' key.

        Returns:
            Dictionary containing:
            - ranked_docs: List of dicts with content, score (3/2/1/0), and has_answer (Y/N).
            - trace: Dictionary with detailed trace information including:
                - answer_presence_trace: Full trace from _analyze_answer_presence_semantic_with_trace
                - keyword_scores: Keyword ranking information
        """
        if not documents:
            return {"ranked_docs": [], "trace": {}}

        # 准备文档内容（截断过长内容）
        doc_contents = []
        for i, doc in enumerate(documents):
            content = doc['content'][:600] if len(doc['content']) > 600 else doc['content']
            doc_contents.append({
                'index': i,
                'content': content,
                'original': doc
            })

        # Step 1: Keyword 排名
        keyword_scores, keyword_ranks = self._compute_keyword_scores_and_ranking(query, doc_contents)

        # Step 2: LLM Listwise 排名
        ranking_order = self._listwise_rank(query, doc_contents)

        # 将排名列表转换为文档索引到排名的映射
        llm_ranks_dict = {}
        for rank_pos, doc_info in enumerate(ranking_order, 1):
            doc_idx = doc_info['index']
            llm_ranks_dict[doc_idx] = rank_pos

        # Step 3: 加权混合
        hybrid_scores = self._compute_hybrid_scores(
            keyword_scores, keyword_ranks,
            llm_ranks_dict, len(doc_contents),
            alpha=self.KEYWORD_ALPHA
        )

        # 按混合分数排序
        sorted_indices = sorted(range(len(doc_contents)),
                           key=lambda i: hybrid_scores.get(i, 0.0), reverse=True)

        # 分析文档内容是否包含答案（使用带 trace 的版本）
        mode = getattr(rag_config, 'HAS_ANSWER_MODE', 'semantic')
        if mode == 'keyword':
            # keyword 模式不支持 trace，返回简化信息
            answer_presence = self._analyze_answer_presence_keyword(query, doc_contents)
            answer_presence_trace = {
                "mode": "keyword",
                "note": "keyword mode does not support trace"
            }
        else:
            # semantic 模式使用带 trace 的版本
            trace_result = self._analyze_answer_presence_semantic_with_trace(query, doc_contents)
            answer_presence = trace_result["results"]
            answer_presence_trace = trace_result["trace"]

        # 转换为结果格式
        results = []
        for rank_pos, idx in enumerate(sorted_indices, 1):
            doc_info = doc_contents[idx]
            original = doc_info['original']

            # 计算归一化的 relevance_score (0-3)
            top_score = hybrid_scores.get(sorted_indices[0], 1.0)
            current_score = hybrid_scores.get(idx, 0.0)
            score = (current_score / top_score * 3) if top_score > 0 else 0.0

            has_answer = answer_presence.get(idx, False)
            kw_rank = keyword_ranks.get(idx, 0)
            llm_rank_val = llm_ranks_dict.get(idx, 0)

            results.append({
                "content": original['content'],
                "metadata": original.get('metadata', {}),
                "relevance_score": round(score, 2),
                "has_answer": "Y" if has_answer else "N",
                "reasoning": f"混合排名: {rank_pos} (KW排名:{kw_rank}, LLM排名:{llm_rank_val})"
            })

        return {
            "ranked_docs": results,
            "trace": {
                "answer_presence_trace": answer_presence_trace,
                "keyword_scores": keyword_scores,
                "keyword_ranks": keyword_ranks,
                "hybrid_method": "weighted_hybrid",
                "keyword_alpha": self.KEYWORD_ALPHA
            }
        }

    def _listwise_rank(self, query: str, doc_contents: List[dict]) -> List[dict]:
        """执行批量 Listwise 排序

        Args:
            query: 查询
            doc_contents: 文档内容列表

        Returns:
            按排名排序的文档列表
        """
        if not doc_contents:
            return []

        # 构建简化 prompt
        docs_text = "\n".join([
            f"{i+1}. {d['content']}"
            for i, d in enumerate(doc_contents)
        ])

        prompt = f"""问题：{query}

文档：
{docs_text}

请按相关性从高到低排序，输出文档编号，用逗号分隔。
例如输出：5,1,7,3,2,8,4,6

只输出编号，不要其他内容。"""

        try:
            response = self.llm.generate(prompt, model=model_config.LARGE_MODEL)

            # 解析结果
            return self._parse_ranking_response(response, doc_contents)

        except Exception as e:
            print(f"Listwise排序失败: {e}")
            # 失败时按原顺序返回
            return doc_contents

    def _compute_keyword_scores_and_ranking(self, query: str, doc_contents: List[dict]):
        """
        计算关键词得分和排名（通用版）

        通用关键词提取策略：
        1. 问句模式匹配：支持多种问句类型
        2. 前缀去除：去除常见引导语
        3. 通用分词：提取有意义的关键词

        Args:
            query: 查询
            doc_contents: 文档内容列表

        Returns:
            (scores, ranks): scores[i] 是文档 i 的得分，ranks[i] 是文档 i 的排名（1=最高）
        """
        # ========== 通用关键词提取 ==========
        keywords_from_query = self._extract_keywords_from_query(query)

        # 分离优先关键词和普通关键词
        priority_keywords = keywords_from_query['priority']
        general_keywords = keywords_from_query['general']

        # 合并所有关键词（去重）
        all_keywords_set = set(priority_keywords + general_keywords)
        all_keywords = list(all_keywords_set)

        # 方案1：减小停用词表
        stop_words = {
            '的', '是', '在', '有', '和', '与', '或', '了', '吗', '呢', '吧', '啊',
            '什么', '怎么', '如何', '为什么', '多少', '哪些', '哪个', '怎样',
            '是不是', '能不能', '一个', '可以', '需要', '应该', '这里',
            '这个', '那么', '使用', '利用', '采用', '通过', '进行', '实现',
            '请问', '请', '介绍一下', '说说', '讲讲', '大概', '主要',
            '哪些', '那个', '这些', '那些', '这样', '那样',
            '问题', '情况', '内容', '相关', '具体', '详细',
        }

        # 统计文档中词频
        doc_word_counts = []
        doc_full_texts = []
        for doc_info in doc_contents:
            content = doc_info['content'].lower()
            doc_full_texts.append(content)
            words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z_][a-zA-Z0-9_.]*|\d+', content)
            word_set = set(w for w in words if w not in stop_words and len(w) >= 2)
            doc_word_counts.append(word_set)

        # 计算 IDF
        N = len(doc_contents)
        df = Counter()
        for words in doc_word_counts:
            for w in set(words):
                df[w] += 1

        # 计算关键词权重
        keyword_weights = {}
        query_tf = Counter(all_keywords)
        for word, tf in query_tf.items():
            # 判断是否是优先关键词
            is_priority = word in priority_keywords
            # IDF
            if df.get(word, 0) > 0:
                idf = math.log(N / df[word])
            else:
                idf = math.log(N + 1)
            # 优先关键词获得更高权重
            weight = tf * idf * (2.0 if is_priority else 1.0)
            keyword_weights[word] = weight

        # 按权重排序，取 top-N
        sorted_kw = sorted(keyword_weights.items(), key=lambda x: x[1], reverse=True)
        final_keywords = dict(sorted_kw[:10])

        # 计算每个文档的关键词得分
        scores = {}
        for i, doc_info in enumerate(doc_contents):
            content_lower = doc_info['content'].lower()
            score = 0.0

            for kw, weight in final_keywords.items():
                kw_lower = kw.lower()

                # 1. 优先关键词：精确匹配给更高权重
                if kw in priority_keywords:
                    if kw_lower in content_lower:
                        score += weight * 3  # 优先词精确匹配 ×3
                    else:
                        # 优先词的子串匹配
                        for j in range(len(kw_lower) - 1):
                            if kw_lower[j:j+2] in content_lower:
                                score += weight * 0.5
                                break

                # 2. 普通关键词：精确匹配
                elif kw_lower in content_lower:
                    score += weight * 2  # 精确匹配 ×2

                # 3. 部分匹配（英文/数字）
                elif len(kw) > 3 and any(part in content_lower for part in [kw_lower[:3], kw_lower[-3:]]):
                    score += weight * 0.5  # 部分匹配 ×0.5

            scores[i] = score

        # 归一化
        max_score = max(scores.values()) if scores else 1.0
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}

        # 计算排名
        sorted_indices = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
        ranks = {idx: rank + 1 for rank, idx in enumerate(sorted_indices)}

        return scores, ranks

    def _extract_keywords_from_query(self, query: str) -> Dict[str, List[str]]:
        """
        通用关键词提取方法

        策略：
        1. 去除常见前缀（引导语）
        2. 问句模式匹配
        3. 分词 + 去停用词

        Args:
            query: 查询字符串

        Returns:
            {
                'priority': [...],  # 优先关键词（从问句模式提取）
                'general': [...]     # 普通关键词（从分词提取）
            }
        """
        original_query = query
        priority_keywords = []
        general_keywords = []

        # ========== 策略1：去除常见前缀 ==========
        prefixes = [
            '请问', '请', '介绍一下', '说说', '讲讲', '大概说一下',
            '简单介绍一下', '简要说明', '简单说', '简要介绍一下',
        ]
        for prefix in prefixes:
            if query.startswith(prefix):
                query = query[len(prefix):].strip()
                break

        # ========== 策略2：问句模式匹配，优先提取多字符复合词 ==========
        # 常见后缀模式（从后往前提取核心概念）
        suffix_patterns = [
            (r'([^的\s]+)是什么', 'last'),
            (r'([^的\s]+)是多少', 'last'),
            (r'([^的\s]+)有哪些', 'last'),
            (r'([^和\s]+)有哪些', 'last'),
            (r'([^的\s]+)在哪里', 'last'),
            (r'([^的\s]+)如何', 'last'),
            (r'([^的\s]+)怎么', 'last'),
            (r'([^的\s]+)为什么', 'last'),
            (r'([^的\s]+)用在哪里', 'last'),
            (r'([^的\s]+)的作用', 'last'),
            (r'([^的\s]+)的原理', 'last'),
            (r'([^的\s]+)的优点', 'last'),
            (r'([^的\s]+)的缺点', 'last'),
            (r'([^和]+)和([^和\s]+)', 'both'),
        ]

        # 常见单字符后缀（只过滤这些）
        common_suffix = {
            '中', '的', '是', '在', '有', '和', '与', '或', '了', '吗', '呢', '吧', '啊',
            '什么', '怎么', '如何', '为什么', '多少', '哪些', '哪个', '怎样',
        }

        matched = False
        for pattern, strategy in suffix_patterns:
            match = re.search(pattern, query)
            if match and not matched:
                groups = match.groups()

                if strategy == 'both' and len(groups) >= 2:
                    words = []
                    for g in groups:
                        if g:
                            w = g.strip()
                            if len(w) >= 2:
                                words.append(w)
                    if words:
                        priority_keywords.extend(words[:2])
                        matched = True
                        break
                elif strategy == 'last' and groups[0]:
                    kw = groups[0].strip()

                    # 检查是否包含重要的多字符词（这些词应该被完整保留）
                    multi_char_terms = ['向量模型', '嵌入模型', 'Embedding', 'embedding',
                                       'LLM', 'RAG', '技术栈', 'EmbeddingModel']
                    for term in multi_char_terms:
                        if term in kw:
                            priority_keywords.append(term)
                            matched = True
                            break
                    if matched:
                        break

                    # 如果没有多字符词，检查是否有 "使用的X" 结构
                    if '使用的' in kw or '用的' in kw:
                        for sep in ['使用的', '用的']:
                            idx = kw.find(sep)
                            if idx != -1:
                                after_sep = kw[idx + len(sep):]
                                # 检查后面是否有模型相关的词
                                if '模型' in after_sep:
                                    model_match = re.search(r'([^\s]+模型)', after_sep)
                                    if model_match:
                                        term = model_match.group(1)
                                        if len(term) >= 3:
                                            priority_keywords.append(term)
                                            matched = True
                                            break
                                if not matched and len(after_sep) >= 2:
                                    tokens = re.findall(r'[\u4e00-\u9fff]+', after_sep)
                                    for tok in tokens:
                                        if tok not in common_suffix and len(tok) >= 2:
                                            priority_keywords.append(tok)
                                            matched = True
                                            break
                                break
                    if matched:
                        break

                    # 尝试找包含技术词的组合
                    tech_words = ['模型', '技术', '方法', '系统', '配置', '参数', '设置']
                    tokens = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z0-9_]+', kw)

                    # 从后往前找包含技术词的词
                    for i in range(len(tokens) - 1, -1, -1):
                        tok = tokens[i]
                        if tok in tech_words and i > 0:
                            # 检查能否组成更长的词
                            if i + 1 < len(tokens):
                                compound = tok
                                for j in range(i - 1, -1, -1):
                                    prev = tokens[j]
                                    if len(prev) >= 2 and prev not in common_suffix:
                                        compound = prev + compound
                                        if compound in kw:
                                            priority_keywords.append(compound)
                                            matched = True
                                            break
                                    else:
                                        break
                                if matched:
                                    break
                            if not matched and i > 0:
                                prev = tokens[i - 1]
                                if len(prev) >= 2 and prev not in common_suffix:
                                    compound = prev + tok
                                    if compound in kw:
                                        priority_keywords.append(compound)
                                        matched = True
                                        break
                        if matched:
                            break

                    # 如果还是没找到，取最后一个有意义的词
                    if not matched:
                        for i in range(len(tokens) - 1, -1, -1):
                            tok = tokens[i]
                            if tok not in common_suffix and len(tok) >= 2:
                                priority_keywords.append(tok)
                                matched = True
                                break

        # ========== 策略3：基于通用分词的补充 ==========
        # 如果没有提取到优先关键词，尝试通用分词
        if not priority_keywords:
            import jieba
            tokens = list(jieba.cut(query))
            stop_words = {
                '的', '是', '在', '有', '和', '与', '或', '了', '吗', '呢', '吧', '啊',
                '什么', '怎么', '如何', '为什么', '多少', '哪些', '哪个', '怎样',
                '是不是', '能不能', '一个', '可以', '需要', '应该', '这里',
                '这个', '那么', '使用', '利用', '采用', '通过', '进行', '实现',
                '问题', '情况', '内容', '相关', '具体', '详细', '项目',
            }
            for tok in tokens:
                if (tok not in stop_words and
                    len(tok) >= 2 and
                    tok not in common_suffix):
                    general_keywords.append(tok)

        return {
            'priority': priority_keywords,
            'general': general_keywords,
            'query': original_query
        }

    def _compute_hybrid_scores(self, keyword_scores: Dict[int, float],
                               keyword_ranks: Dict[int, int],
                               llm_ranks: Dict[int, int],
                               n_docs: int,
                               alpha: float = 0.5) -> Dict[int, float]:
        """
        计算加权混合分数

        综合评分 = α * keyword_score + (1-α) * llm_score

        Args:
            keyword_scores: 关键词得分
            keyword_ranks: 关键词排名
            llm_ranks: LLM 排名
            n_docs: 文档数量
            alpha: 关键词权重

        Returns:
            每个文档的混合分数
        """
        beta = 1.0 - alpha
        hybrid_scores = {}

        for i in range(n_docs):
            # Keyword 排名转分数：rank 1 -> 3.0, rank 2 -> 2.5, ...
            kw_rank = keyword_ranks.get(i, n_docs)
            kw_relevance = max(0, 3 - (kw_rank - 1) * 0.5) / 3.0  # 归一化到 0-1

            # LLM 排名转分数
            llm_rank = llm_ranks.get(i, n_docs)
            llm_relevance = max(0, 3 - (llm_rank - 1) * 0.5) / 3.0  # 归一化到 0-1

            hybrid_scores[i] = alpha * kw_relevance + beta * llm_relevance

        return hybrid_scores

    def _parse_ranking_response(self, response: str, doc_contents: List[dict]) -> List[dict]:
        """解析排名响应

        Args:
            response: LLM响应文本
            doc_contents: 原始文档列表

        Returns:
            按排名排序的文档列表
        """
        results = []

        # 提取数字序列
        numbers = re.findall(r'\d+', response)

        if numbers:
            seen = set()
            rank = 1

            for num in numbers:
                idx = int(num) - 1  # 转为0-based
                if 0 <= idx < len(doc_contents) and idx not in seen:
                    seen.add(idx)
                    results.append(doc_contents[idx])
                    rank += 1

            # 如果解析出的文档数不够，补全剩余文档
            if len(results) < len(doc_contents):
                all_indices = set(range(len(doc_contents)))
                missing = all_indices - seen
                for idx in missing:
                    results.append(doc_contents[idx])

            return results

        # 完全失败，返回原顺序
        return doc_contents

    def _analyze_answer_presence(self, query: str, doc_contents: List[dict]) -> Dict[int, bool]:
        """分析文档内容是否包含答案

        根据 HAS_ANSWER_MODE 配置选择不同的判断模式：
        - keyword: 关键词匹配模式
        - semantic: 语义匹配模式（LLM 判断）
        - hybrid: 混合模式（keyword + semantic with context）

        Args:
            query: 查询问题
            doc_contents: 文档内容列表

        Returns:
            字典，key 为文档 index，value 为 True 表示包含答案
        """
        if not doc_contents:
            return {}

        mode = getattr(rag_config, 'HAS_ANSWER_MODE', 'semantic')

        if mode == 'keyword':
            return self._analyze_answer_presence_keyword(query, doc_contents)
        elif mode == 'hybrid':
            return self._analyze_answer_presence_hybrid_with_context(query, doc_contents)
        else:
            return self._analyze_answer_presence_semantic(query, doc_contents)

    def _analyze_answer_presence_keyword(self, query: str, doc_contents: List[dict]) -> Dict[int, bool]:
        """V1: 使用关键词匹配判断答案存在性

        从查询中提取关键术语，检查文档是否包含这些术语。

        Args:
            query: 查询问题
            doc_contents: 文档内容列表

        Returns:
            字典，key 为文档 index，value 为 True 表示包含答案
        """
        # 从查询中提取关键术语（去除停用词）
        stop_words = {'的', '是', '在', '有', '和', '与', '或', '了', '吗', '呢', '吧', '啊', '什么', '怎么', '如何', '为什么',
                      '默认', '多少', '哪些', '哪个', '怎样', '如何', '为什么', '是不是', '能不能'}

        # 使用正则分词：匹配中文词、英文词/变量名、数字等
        words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z_][a-zA-Z0-9_.]*|\d+', query)

        # 过滤停用词，选择有意义的关键词
        # 中文词长度>=2，英文词长度>=3（排除 py, id 等太短的词）
        keywords = []
        for w in words:
            if w in stop_words:
                continue
            if re.search(r'[\u4e00-\u9fff]', w):  # 中文词
                if len(w) >= 2:
                    keywords.append(w)
            else:  # 英文词或变量名
                if len(w) >= 3:
                    keywords.append(w)
        keywords = keywords[:5]

        result = {}
        for i, doc_info in enumerate(doc_contents):
            content = doc_info['content']
            # 检查关键词在文档中出现的数量
            match_count = sum(1 for kw in keywords if kw in content)
            # 至少匹配一个关键词即判定为有答案
            result[i] = match_count >= 1 if keywords else False

        return result

    def _analyze_answer_presence_semantic(self, query: str, doc_contents: List[dict]) -> Dict[int, bool]:
        """V2: 使用 LLM 判断答案存在性

        使用 LLM 判断每个文档是否包含对查询问题的答案内容。
        使用简洁的 prompt 提高 LLM 判断准确性。

        Args:
            query: 查询问题
            doc_contents: 文档内容列表

        Returns:
            字典，key 为文档 index，value 为 True 表示包含答案
        """
        # 构建简洁 prompt
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])

        prompt = f"""问题：{query}

文档：
{docs_text}

判断每个文档是否包含答案。
包含答案 → Y
不包含答案 → N

输出格式：
文档1: Y
文档2: N"""

        try:
            response = self.llm.generate(prompt, model=model_config.LARGE_MODEL)
            return self._parse_answer_presence_response(response, doc_contents)
        except Exception as e:
            print(f"答案内容分析失败: {e}")
            # 失败时默认返回 False（不标记任何文档有答案）
            return {i: False for i in range(len(doc_contents))}

    def _analyze_answer_presence_semantic_with_trace(self, query: str, doc_contents: List[dict]) -> Dict[str, Any]:
        """V2: 使用 LLM 判断答案存在性（带详细日志）

        使用 LLM 判断每个文档是否包含对查询问题的答案内容，
        并记录判断依据、prompt 和模型原始响应。

        Args:
            query: 查询问题
            doc_contents: 文档内容列表

        Returns:
            字典，包含：
            - results: Dict[int, bool] - key 为文档 index，value 为 True 表示包含答案
            - trace: Dict - 详细日志信息
        """
        # 构建 prompt，让 LLM 判断每个文档是否包含答案
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])

        prompt = f"""问题：{query}

文档：
{docs_text}

请分析每个文档是否包含能够回答上述问题的答案内容。
判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 包含代码/配置中的定义、赋值、参数值等（如 CONFIG = value）→ Y
- 包含表格中的相关数据行 → Y
- 只有相关背景知识但没有直接答案 → N
- 文档内容与问题完全不相关 → N
- 不确定 → N

输出格式：
对于每个文档，输出一行：文档序号: Y 或 N
例如：
文档1: Y
文档2: N
文档3: N

只输出判断结果，不要其他内容。"""

        raw_response = None
        results = {i: False for i in range(len(doc_contents))}
        error = None

        try:
            raw_response = self.llm.generate(prompt, model=model_config.LARGE_MODEL)
            results = self._parse_answer_presence_response(raw_response, doc_contents)
        except Exception as e:
            error = str(e)
            print(f"答案内容分析失败: {e}")

        # 构建详细日志
        doc_judgments = []
        for i, doc_info in enumerate(doc_contents):
            doc_id = doc_info.get('original', {}).get('metadata', {}).get('chunk_id', f"doc_{i}")
            # 从解析结果中获取该文档的判断
            judgment = "Y" if results.get(i, False) else "N"
            doc_judgments.append({
                "doc_index": i,
                "doc_id": doc_id,
                "content_preview": doc_info['content'][:100],
                "judgment": judgment,
                "raw_response": raw_response  # 原始响应包含所有文档的判断
            })

        trace = {
            "query": query,
            "prompt": prompt,
            "raw_llm_response": raw_response,
            "num_docs": len(doc_contents),
            "judgments": doc_judgments,
            "error": error
        }

        return {
            "results": results,
            "trace": trace
        }

    def _extract_keywords_for_has_answer(self, query: str) -> List[str]:
        """改进的关键词提取方法，用于has_answer判断

        核心思路：
        1. 去除常见前缀
        2. 识别"X使用的Y"结构，提取Y中的技术词
        3. 识别"X是什么"结构，提取X中的技术词
        4. 使用技术词后缀过滤

        Args:
            query: 查询字符串

        Returns:
            提取的关键词列表
        """
        # 1. 去除常见前缀
        prefixes = ['请问', '请', '介绍一下', '说说', '讲讲', '大概说一下',
                    '简单介绍一下', '简要说明', '简单说', '简要介绍一下']
        for prefix in prefixes:
            if query.startswith(prefix):
                query = query[len(prefix):]
                break

        keywords = []

        # 2. 技术词后缀
        tech_suffixes = ['模型', '技术', '方法', '系统', '框架', '架构', '配置', '参数',
                        '数据库', '模块', '组件', '引擎', '平台', '工具', '库', '方案',
                        '版本', '格式', '标准', '协议', '接口', '服务', '特点', '特性',
                        '方式', '策略', '算法']

        # 3. 模式1: "X使用的Y" -> 提取Y
        # 例如 "核心技术栈中使用的向量模型" -> "向量模型"
        use_match = re.search(r'(?:中)?使用的([^\s，。、；：""''（）【】！？]+)', query)
        if use_match:
            term = use_match.group(1)
            # 提取技术词（从后往前找技术词，取完整的词）
            for suffix in tech_suffixes:
                idx = term.rfind(suffix)  # 从后往前找
                if idx != -1:
                    # 提取从开头到技术词结束的内容
                    extracted = term[:idx+len(suffix)]
                    if len(extracted) >= 2:
                        keywords.append(extracted)

        # 4. 模式2: "X是什么/X有多少" -> 提取X
        what_patterns = [
            r'的([^\s，。、；：""''（）【】！？]+)是什么',
            r'的([^\s，。、；：""''（）【】！？]+)是多少',
            r'的([^\s，。、；：""''（）【】！？]+)有哪些',
        ]

        for pattern in what_patterns:
            match = re.search(pattern, query)
            if match:
                term = match.group(1)
                for suffix in tech_suffixes:
                    idx = term.rfind(suffix)
                    if idx != -1:
                        extracted = term[:idx+len(suffix)]
                        if len(extracted) >= 2 and extracted not in keywords:
                            keywords.append(extracted)

        # 5. 模式3: "X和Y" -> 提取X和Y
        and_match = re.search(r'([^ ，、；：""''（）【】！？]+)和([^ ，、；：""''（）【】！？]+)', query)
        if and_match:
            x, y = and_match.groups()
            for part in [x, y]:
                for suffix in tech_suffixes:
                    if suffix in part:
                        idx = part.find(suffix)
                        extracted = part[:idx+len(suffix)]
                        if len(extracted) >= 2 and extracted not in keywords:
                            keywords.append(extracted)
                        break

        # 6. 如果keywords为空或很少，使用jieba分词
        if len(keywords) < 2:
            import jieba
            tokens = list(jieba.cut(query))

            stop_words = {'的', '是', '在', '有', '和', '与', '或', '了', '吗', '呢', '吧', '啊',
                         '什么', '怎么', '如何', '为什么', '多少', '哪些', '哪个', '怎样',
                         '是不是', '能不能', '一个', '可以', '需要', '应该', '这里',
                         '这个', '那么', '使用', '利用', '采用', '通过', '进行', '实现',
                         '问题', '情况', '内容', '相关', '具体', '详细', '项目',
                         '这个', '那个', '这些', '那些', '这样', '那样', '怎么样',
                         '目标', '过程', '结果', '原因', '理由'}

            for tok in tokens:
                if tok in stop_words or len(tok) < 2:
                    continue
                if any(suffix in tok for suffix in tech_suffixes):
                    if tok not in keywords:
                        keywords.append(tok)

        # 7. 去重，保持顺序
        seen = set()
        unique_keywords = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique_keywords.append(kw)

        return unique_keywords[:5]

    def _analyze_answer_presence_hybrid_with_context(self, query: str, doc_contents: List[dict]) -> Dict[int, bool]:
        """V3: 混合模式 - keyword 和 LLM 共识策略

        核心设计：
        1. 先用 keyword 进行初步判断
        2. 用 LLM 进行语义判断
        3. 只有当 keyword 和 LLM 都认为 Y 时，才标记 Y
        4. 当两者不一致时，以 LLM 的语义判断为准

        这种方式利用 keyword 快速筛选，同时通过 LLM 进行语义验证，
        减少误判。

        Args:
            query: 查询问题
            doc_contents: 文档内容列表

        Returns:
            字典，key 为文档 index，value 为 True 表示包含答案
        """
        # Step 1: Keyword 初步分析（使用改进的关键词提取）
        keywords = self._extract_keywords_for_has_answer(query)

        # 获取每个文档的 keyword 分析结果
        keyword_results = {}
        for i, doc_info in enumerate(doc_contents):
            content = doc_info['content']
            matched_kws = [kw for kw in keywords if kw in content]
            match_count = len(matched_kws)
            keyword_results[i] = {
                'matched_keywords': matched_kws,
                'match_count': match_count,
                'has_answer': match_count >= 1 if keywords else False
            }

        # Step 2: LLM 语义判断（使用详细 prompt）
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])

        prompt = f"""问题：{query}

文档：
{docs_text}

请分析每个文档是否包含能够回答上述问题的答案内容。
判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 包含代码/配置中的定义、赋值、参数值等（如 CONFIG = value）→ Y
- 包含表格中的相关数据行 → Y
- 只有相关背景知识但没有直接答案 → N
- 文档内容与问题完全不相关 → N
- 不确定 → N

输出格式：
对于每个文档，输出一行：文档序号: Y 或 N
例如：
文档1: Y
文档2: N
文档3: N

只输出判断结果，不要其他内容。"""

        try:
            response = self.llm.generate(prompt, model=model_config.LARGE_MODEL)
            llm_results = self._parse_answer_presence_response(response, doc_contents)
        except Exception as e:
            print(f"混合模式答案内容分析失败: {e}")
            # LLM 失败时回退到 keyword 结果
            return {i: kw_data.get('has_answer', False) for i, kw_data in keyword_results.items()}

        # Step 3: 共识策略
        # 只有当 keyword 和 LLM 都认为 Y 时，才标记 Y
        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = keyword_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_results.get(i, False)

            # 共识策略：两者都 Y 才 Y，否则 N
            final_results[i] = kw_has_answer and llm_has_answer

        return final_results

    def _parse_answer_presence_response(self, response: str, doc_contents: List[dict]) -> Dict[int, bool]:
        """解析答案存在性分析响应

        Args:
            response: LLM响应文本
            doc_contents: 原始文档列表

        Returns:
            字典，key 为文档 index，value 为 True 表示包含答案
        """
        result = {i: False for i in range(len(doc_contents))}

        # 匹配 "文档X: Y" 或 "文档X:Y" 模式
        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)

        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(doc_contents):
                result[doc_num - 1] = has_answer

        return result

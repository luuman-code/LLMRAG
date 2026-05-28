"""
RAG 系统信息配置
提供 RAG 系统机制说明和 Prompt 模板，供测试集生成器和评分器使用。
"""

from typing import Dict, List, Any


# ============================================================================
# RAG 系统信息
# ============================================================================

RAG_SYSTEM_INFO = {
    "name": "LLMRAG",
    "description": "基于本地 LLM 的检索增强生成系统",
    "version": "2.7",
    "config": {
        "CHUNK_SIZE": 500,
        "CHUNK_OVERLAP": 50,
        "TOP_K_RETRIEVAL": 8,
        "COARSE_TOP_K": 8,
        "FINE_TOP_K": 8,
        "MIN_RELEVANCE_SCORE": 1.0,
        "RRF_K": 60,
        "AUTO_HYDE_ENABLED": True,
        "NUM_QUERY_VARIANTS": 2,
    },
    "models": {
        "embedding": "bge-large-zh-v1.5",
        "small": "qwen2.5:1.5b-instruct-q4_K_M",
        "large": "qwen2.5:3b",
        "reranker": "bge-reranker-base"
    },
    "stages": ["retrieval", "coarse_ranking", "fine_ranking", "generation"]
}


# ============================================================================
# 测试集生成 Prompt
# ============================================================================

TEST_GENERATION_PROMPT = """你是一个 RAG 系统测试专家。请为以下文档生成测试问题。

## 文档信息
- 文档路径: {document_path}
- 文档类型: {document_type}
- 分块策略: {chunking_strategy}

## 问题要求
1. 生成 {num_questions} 个测试问题
2. 每个问题必须基于文档实际内容
3. 问题类型分布: factual(40%), comprehension(20%), analysis(20%), reasoning(10%), evaluation(10%)
4. 难度分布: easy(30%), medium(50%), hard(20%)
5. 必须包含 3-5 个 `key_points` 用于答案验证

## 问题结构
每个问题需要包含:
- question_id: 问题编号
- category: 问题类别
- difficulty: 难度等级 (easy|medium|hard)
- question_type: 问题类型 (factual|comprehension|analysis|reasoning|evaluation)
- rag_stage: 测试的 RAG 阶段 (retrieval|ranking|generation)
- question: 问题文本
- expected_answer: 期望的答案要点 (2-4 个关键点)
- key_points: 评估关键点 (3-5 个用于判断答案质量的关键信息)
- test_rag_aspects: 测试涉及的 RAG 方面 (数组，如 ["检索", "精排", "生成"])
- evaluation_criteria: 评分标准说明
- expected_hyde_trigger: 是否期望触发 HyDE (true|false)，reasoning 类型问题应为 true
- expected_supplement_trigger: 是否期望触发补充检索 (true|false)，advanced 难度问题应为 true
- expected_has_answer_content: 期望答案所在文档的内容描述（用于验证 has_answer 标记），格式为包含至少3个关键词的字符串数组

### 8. 答案要求
- expected_answer: 简洁的参考答案 (1-3 句话)
- key_points: 3-5 个必须包含的关键信息点
- test_rag_aspects: 数组，如 ["分块策略", "查询改写", "检索", "粗排", "精排", "答案生成"] 中选择适用的
- evaluation_criteria: 如何判断答案质量的详细标准
- expected_hyde_trigger: 布尔值，表示该问题是否设计为触发 HyDE 机制
- expected_supplement_trigger: 布尔值，表示该问题是否设计为触发补充检索机制
- expected_has_answer_content: 字符串数组，包含至少3个关键词，用于标识期望答案所在的文档内容（用于白盒验证 has_answer 标记准确性）

## 输出格式
请以 JSON 格式输出，结构如下：
{{
    "metadata": {{
        "document_path": "...",
        "document_type": "...",
        "chunking_strategy": "...",
        "num_questions": N,
        "generated_by": "TestDatasetGenerator",
        "llm_model": "{model}"
    }},
    "questions": [
        {{
            "question_id": 1,
            "category": "basic_info",
            "difficulty": "easy",
            "question_type": "factual",
            "rag_stage": "retrieval",
            "question": "...",
            "expected_answer": "...",
            "key_points": ["...", "..."],
            "test_rag_aspects": ["检索", "粗排"],
            "evaluation_criteria": "...",
            "expected_hyde_trigger": false,
            "expected_supplement_trigger": false,
            "expected_has_answer_content": ["关键词1", "关键词2", "关键词3"]
        }},
        ...
    ]
}}

## 注意事项
1. 问题必须基于文档实际内容，不可编造
2. key_points 应具体可评估，避免模糊描述
3. 问题文本清晰明确，不含歧义
4. 考虑 RAG 系统的检索特点，问题应能通过关键词或语义检索到相关内容
5. test_rag_aspects 必须至少包含一个 RAG 阶段标签
6. 类别、类型、难度、阶段分布应尽量均衡
7. expected_has_answer_content 中的关键词应来自实际文档内容，用于验证精排阶段 has_answer 标记的准确性"""


# ============================================================================
# 评分 Prompt（优化版 v2）
# ============================================================================

# 本地 LLM 评分 Prompt（批次处理）- 优化版
LOCAL_SCORING_PROMPT_V2 = """你是一个 RAG 系统评估专家。请对以下测试结果评分。

## 评分指标（10分制）
- relevance: 回答与问题的相关程度（需结合 key_points 匹配判断）
- efficiency: 检索和回答效率
- answer_quality: 答案准确性、完整性（基于 key_points 匹配率）
- retrieval_quality: 检索结果相关性（基于 has_answer 标记）

## 【关键】评分必须参考以下 Ground Truth
{ground_truth_context}

## 【重要】本批次需要评分的问题ID: {question_ids}
必须为每个问题返回正确的question_id，不要随意编造ID。

## 测试问题
{questions_context}

## RAG系统输出
{test_results}

## 评分计算规则（必须遵守）

### 1. answer_quality 计算（基于 key_points 匹配率）
- 从回答中提取与 key_points 匹配的关键信息
- 匹配率 = 匹配到的 key_points 数量 / 总 key_points 数量
- 分数 = 匹配率 * 10
- 注意：如果回答明确表示"无法从文档中找到答案"且确实没有匹配到 key_points，给 2-4 分（诚实但无效）

### 2. relevance 计算（结合 key_points 匹配 + 回答针对性）
- key_points 匹配率 * 6 + 回答对问题的针对性 * 4
- 针对性：完全针对(4分)、基本针对(3分)、部分针对(2分)、不针对(0分)

### 3. retrieval_quality 计算（基于 has_answer 标记）
- top-3 文档的 has_answer 准确率
- 如果 top-3 中 has_answer=Y 且检索结果确实相关，得高分
- 如果 has_answer=N 但实际相关，得低分（精排误判）

## 输出格式（JSON数组，只输出JSON不要其他文字）
[
    {{"question_id": {first_id}, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由", "efficiency_reason": "理由", "answer_quality_reason": "理由", "retrieval_quality_reason": "理由", "key_points_match": [true, true, false], "has_answer_correct": true}},
    {{"question_id": {second_id}, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由", "efficiency_reason": "理由", "answer_quality_reason": "理由", "retrieval_quality_reason": "理由", "key_points_match": [true, false, false], "has_answer_correct": false}}
]"""

# 云端 LLM 评分 Prompt（一次性处理）- 优化版
CLOUD_SCORING_PROMPT_V2 = """你是一个专业的 RAG 系统评估专家。请对以下完整的测试结果进行批量评分。

## 评分指标体系（每项 10 分制，满分 10 分）

### 【重要】评分必须基于 Ground Truth

每个问题都有预设的 key_points（关键信息点），评分时必须检查回答是否包含这些关键信息。

### 指标定义

**1. answer_quality (答案质量) - 权重: 40%**
- 计算方式：key_points 匹配率 × 10
- 10分: 包含全部 key_points，无幻觉
- 7-9分: 包含大部分 key_points (≥60%)
- 4-6分: 包含部分 key_points (≥30%)
- 1-3分: 包含少量 key_points (<30%) 或有幻觉
- 0分: 完全不包含 key_points 或完全错误

**2. relevance (相关性) - 权重: 30%**
- 计算方式：key_points 匹配率 × 6 + 回答针对性 × 4
- 针对性评估：
  - 4分: 完全针对问题核心
  - 3分: 基本针对问题
  - 2分: 部分偏离问题
  - 0分: 完全偏离问题

**3. retrieval_quality (检索质量) - 权重: 30%**
- 计算方式：基于 top-3 文档的 has_answer 标记准确率
- 评估精排阶段 has_answer 判断是否正确
- 10分: has_answer 标记完全准确
- 7-9分: has_answer 基本准确
- 4-6分: has_answer 有部分错误
- 0分: has_answer 完全错误或缺失

**4. efficiency (效率) - 权重: 0%（仅供参考）**
- 基于回答长度和检索轮次

## Ground Truth 数据
{ground_truth_context}

## 测试数据

### 测试集元数据
{dataset_metadata}

### 测试问题与期望答案
{questions_context}

### RAG 系统实际输出
{test_results}

## 评分输出要求
1. 对每个问题进行评分，必须包含 key_points_match 和 has_answer_correct 字段
2. 每个指标的评分必须包含 reason 说明
3. 特别关注：幻觉问题（回答中包含文档没有的信息）、检索漂移、答案不完整

## 输出格式
请以 JSON 数组格式输出：
```json
[
    {{
        "question_id": 1,
        "answer_quality": X.X,
        "answer_quality_reason": "评分理由...",
        "relevance": X.X,
        "relevance_reason": "评分理由...",
        "retrieval_quality": X.X,
        "retrieval_quality_reason": "评分理由...",
        "efficiency": X.X,
        "efficiency_reason": "评分理由...",
        "key_points_match": [true, true, false],  // 每个 key_point 是否被回答包含
        "has_answer_correct": true,  // has_answer 标记是否正确
        "total_score": X.X
    }},
    ...
]
```"""


# ============================================================================
# 旧版评分 Prompt（保留兼容）
# ============================================================================

# 本地 LLM 评分 Prompt（批次处理）
LOCAL_SCORING_PROMPT = """你是一个 RAG 系统评估专家。请对以下测试结果评分。

## 评分指标（10分制）
- relevance: 回答与问题的相关程度
- efficiency: 检索和回答效率
- answer_quality: 答案准确性、完整性
- retrieval_quality: 检索结果相关性

## 【重要】本批次需要评分的问题ID: {question_ids}
必须为每个问题返回正确的question_id，不要随意编造ID。

## 测试问题
{questions_context}

## RAG系统输出
{test_results}

## 输出格式（JSON数组，只输出JSON不要其他文字）
[
    {{"question_id": {first_id}, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由", "efficiency_reason": "理由", "answer_quality_reason": "理由", "retrieval_quality_reason": "理由"}},
    {{"question_id": {second_id}, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由", "efficiency_reason": "理由", "answer_quality_reason": "理由", "retrieval_quality_reason": "理由"}}
]}"""

# 云端 LLM 评分 Prompt（一次性处理）
CLOUD_SCORING_PROMPT = """你是一个专业的 RAG 系统评估专家。请对以下完整的测试结果进行批量评分。

## 评分指标体系（每项 10 分制，满分 10 分）

### 指标定义

**1. relevance (相关性) - 权重: 25%**
- 10分: 回答完全针对问题，核心信息完全匹配
- 7-9分: 回答基本相关，有少量偏离
- 4-6分: 回答部分相关，需要补充信息
- 1-3分: 回答偏离问题核心
- 0分: 回答与问题无关

**2. efficiency (效率) - 权重: 25%**
- 10分: 检索步骤最优，回答简洁准确
- 7-9分: 检索效率良好，回答较为简洁
- 4-6分: 检索或回答有一定冗余
- 1-3分: 检索明显冗余或回答过于冗长
- 0分: 极低效的检索或完全偏离的回答

**3. answer_quality (答案质量) - 权重: 25%**
- 10分: 准确、完整、条理清晰、无幻觉
- 7-9分: 基本准确完整，有小瑕疵
- 4-6分: 存在不准确或不够完整
- 1-3分: 有明显错误或幻觉
- 0分: 完全错误或大量幻觉

**4. retrieval_quality (检索质量) - 权重: 25%**
- 10分: 检索结果精准，全部相关
- 7-9分: 检索结果基本准确
- 4-6分: 存在不相关或低相关结果
- 1-3分: 大部分检索结果不相关
- 0分: 检索结果完全无关

## 测试数据

### 测试集元数据
{dataset_metadata}

### 测试问题与期望答案
{questions_context}

### RAG 系统实际输出
{test_results}

## 输出要求
1. 对每个问题进行评分，输出完整的评分结果
2. 每个指标的评分必须包含 reason 说明
3. 计算每个问题的总分（四个指标的平均值）
4. 特别关注：幻觉问题、检索漂移、答案不完整

## 输出格式
请以 JSON 数组格式输出：
```json
[
    {{
        "question_id": 1,
        "relevance": X.X,
        "relevance_reason": "评分理由...",
        "efficiency": X.X,
        "efficiency_reason": "评分理由...",
        "answer_quality": X.X,
        "answer_quality_reason": "评分理由...",
        "retrieval_quality": X.X,
        "retrieval_quality_reason": "评分理由...",
        "total_score": X.X
    }},
    ...
]
```"""


# ============================================================================
# 其他辅助 Prompt
# ============================================================================

def get_rag_system_info() -> Dict[str, Any]:
    """返回 RAG 系统信息"""
    return RAG_SYSTEM_INFO


def get_scoring_prompt_local(
    questions_context: str,
    test_results: str,
    question_ids: list = None,
    ground_truth_context: str = None,
    use_v2: bool = False
) -> str:
    """生成本地评分 Prompt

    Args:
        questions_context: 问题与期望答案上下文
        test_results: RAG 系统实际输出
        question_ids: 本批次的问题ID列表（可选）
        ground_truth_context: Ground Truth 上下文（key_points 等）
        use_v2: 是否使用 v2 版本评分

    Returns:
        格式化的本地评分 Prompt
    """
    # 如果没有提供question_ids，使用空列表
    if question_ids is None:
        question_ids = []

    first_id = question_ids[0] if len(question_ids) > 0 else 1
    second_id = question_ids[1] if len(question_ids) > 1 else 2

    if use_v2 and ground_truth_context:
        return LOCAL_SCORING_PROMPT_V2.format(
            ground_truth_context=ground_truth_context,
            questions_context=questions_context,
            test_results=test_results,
            question_ids=question_ids,
            first_id=first_id,
            second_id=second_id
        )

    return LOCAL_SCORING_PROMPT.format(
        questions_context=questions_context,
        test_results=test_results,
        question_ids=question_ids,
        first_id=first_id,
        second_id=second_id
    )


def get_scoring_prompt_cloud(
    dataset_metadata: str,
    questions_context: str,
    test_results: str,
    ground_truth_context: str = None,
    use_v2: bool = False
) -> str:
    """生成云端评分 Prompt

    Args:
        dataset_metadata: 测试集元数据
        questions_context: 问题与期望答案上下文
        test_results: RAG 系统实际输出
        ground_truth_context: Ground Truth 上下文（key_points 等）
        use_v2: 是否使用 v2 版本评分

    Returns:
        格式化的云端评分 Prompt
    """
    if use_v2 and ground_truth_context:
        return CLOUD_SCORING_PROMPT_V2.format(
            ground_truth_context=ground_truth_context,
            dataset_metadata=dataset_metadata,
            questions_context=questions_context,
            test_results=test_results
        )

    return CLOUD_SCORING_PROMPT.format(
        dataset_metadata=dataset_metadata,
        questions_context=questions_context,
        test_results=test_results
    )


def build_ground_truth_context(test_results: List[Dict]) -> str:
    """构建 Ground Truth 上下文字符串

    Args:
        test_results: 测试结果列表

    Returns:
        格式化的 Ground Truth 上下文字符串
    """
    lines = []
    lines.append("## Ground Truth 数据")
    lines.append("")

    for result in test_results:
        q_id = result.get('question_id', 'N/A')
        question = result.get('question', '')
        key_points = result.get('key_points', [])
        expected_answer = result.get('expected_answer', '')

        lines.append(f"问题 {q_id}: {question}")
        lines.append(f"  期望答案: {expected_answer}")
        lines.append(f"  关键信息点 (key_points): {', '.join(key_points)}")
        lines.append("")

    return "\n".join(lines)


def get_hyde_evaluation_prompt(question: str, hyde_result: str, expected_type: str) -> str:
    """生成 HyDE 评估 Prompt

    Args:
        question: 原始问题
        hyde_result: HyDE 生成的结果
        expected_type: 期望的查询类型

    Returns:
        格式化的 HyDE 评估 Prompt
    """
    return f"""评估 HyDE 生成的假设文档质量。

## 原始问题
{question}

## HyDE 生成的假设文档
{hyde_result}

## 期望的查询类型
{expected_type}

## 评估维度
1. 假设文档是否与问题相关
2. 假设文档是否包含推理过程（如果期望类型是 reasoning）
3. 假设文档的信息是否合理

## 输出格式
请以 JSON 格式输出：
{{
    "relevance": X.X,  // 0-10 分
    "reasoning_quality": X.X,  // 0-10 分（仅对 reasoning 类型有意义）
    "overall": X.X,  // 0-10 分
    "reason": "评估理由..."
}}"""


def get_supplement_evaluation_prompt(
    question: str,
    supplement_result: str,
    original_docs: List[str]
) -> str:
    """生成补充检索评估 Prompt

    Args:
        question: 原始问题
        supplement_result: 补充检索的结果
        original_docs: 原始检索结果

    Returns:
        格式化的补充检索评估 Prompt
    """
    docs_str = "\n".join([f"- {doc[:100]}..." for doc in original_docs[:3]])

    return f"""评估补充检索是否提供了额外有价值的信息。

## 原始问题
{question}

## 补充检索结果
{supplement_result[:500]}...

## 原始检索结果（top-3）
{docs_str}

## 评估维度
1. 补充结果是否解决了原始检索的不足
2. 补充结果是否与问题真正相关
3. 补充结果的信息是否有价值

## 输出格式
请以 JSON 格式输出：
{{
    "provides_value": true/false,
    "relevance": X.X,  // 0-10 分
    "value_assessment": "评估理由..."
}}"""


def get_rag_stage_info() -> Dict[str, Any]:
    """返回 RAG 阶段信息"""
    return {
        "retrieval": {
            "description": "检索阶段，从向量数据库中检索相关文档",
            "metrics": ["precision@k", "recall@k", "mrr"],
            "components": ["vector_store", "bm25_index", "multi_retriever"]
        },
        "coarse_ranking": {
            "description": "粗排阶段，使用轻量级模型排序候选文档",
            "metrics": ["coarse_score", "hit_rate"],
            "components": ["coarse_ranker"]
        },
        "fine_ranking": {
            "description": "精排阶段，使用 LLM 判断文档是否包含答案",
            "metrics": ["has_answer_accuracy", "relevance_score"],
            "components": ["fine_ranker"]
        },
        "generation": {
            "description": "生成阶段，基于检索结果生成答案",
            "metrics": ["answer_quality", "hallucination_rate"],
            "components": ["answer_generator"]
        }
    }


# ============================================================================
# Prompt 模板获取函数（统一入口）
# ============================================================================

def get_prompt_template(template_name: str) -> str:
    """获取 Prompt 模板

    Args:
        template_name: 模板名称

    Returns:
        模板字符串
    """
    templates = {
        "test_generation": TEST_GENERATION_PROMPT,
        "scoring_local": LOCAL_SCORING_PROMPT,
        "scoring_cloud": CLOUD_SCORING_PROMPT,
        "scoring_local_v2": LOCAL_SCORING_PROMPT_V2,
        "scoring_cloud_v2": CLOUD_SCORING_PROMPT_V2,
    }
    return templates.get(template_name, "")


# ============================================================================
# 缺失的函数（从旧版本恢复）
# ============================================================================

# 文档类型配置
DOCUMENT_TYPES = {
    ".md": "Markdown",
    ".txt": "Text",
    ".pdf": "PDF",
    ".docx": "Word",
    ".html": "HTML",
    ".json": "JSON",
}

# 云端 LLM 配置
CLOUD_LLM_CONFIG = {
    "provider": "DeepSeek",
    "model": "deepseek-v4-flash",
    "base_url": "https://api.deepseek.com",
    "api_key": None,  # 需要用户配置
}

# 测试集生成 Prompt（简化版）
TEST_DATASET_GENERATION_PROMPT = """你是一个 RAG 系统测试专家。请为以下文档生成测试问题。

## 文档信息
- 文档路径: {document_path}
- 文档类型: {document_type}

## 要求
1. 生成 {num_questions} 个测试问题
2. 问题必须基于文档实际内容
3. 每题包含: question, expected_answer, key_points

## 输出格式
请以 JSON 格式输出：
{{
    "questions": [
        {{
            "question_id": 1,
            "question": "...",
            "expected_answer": "...",
            "key_points": ["...", "..."]
        }}
    ]
}}"""


def get_test_dataset_prompt(
    document_path: str,
    document_type: str,
    num_questions: int = 20
) -> str:
    """生成测试数据集的 Prompt

    Args:
        document_path: 文档路径
        document_type: 文档类型
        num_questions: 生成问题数量

    Returns:
        格式化的 Prompt
    """
    return TEST_DATASET_GENERATION_PROMPT.format(
        document_path=document_path,
        document_type=document_type,
        num_questions=num_questions
    )


def get_focused_prompt(focus: str = "hyde") -> str:
    """生成针对性测试的 Prompt

    Args:
        focus: 聚焦类型 ("hyde", "supplement", "robustness")

    Returns:
        格式化的 Prompt
    """
    if focus == "hyde":
        return """你是一个 RAG 系统测试专家。请为 HyDE 机制生成针对性测试问题。

## 问题要求
1. 生成关于推理类型的问题（需要触发 HyDE）
2. 问题应该涉及多步骤推理或需要假设文档辅助理解
3. 每题包含: question, expected_answer, key_points, expected_hyde_trigger=true

## 输出格式
请以 JSON 格式输出：
{{
    "questions": [...]
}}"""
    elif focus == "supplement":
        return """你是一个 RAG 系统测试专家。请为补充检索机制生成针对性测试问题。

## 问题要求
1. 生成需要补充检索才能完整回答的问题
2. 问题应该涉及多个知识点或需要扩展检索
3. 每题包含: question, expected_answer, key_points, expected_supplement_trigger=true

## 输出格式
请以 JSON 格式输出：
{{
    "questions": [...]
}}"""
    else:
        return ""

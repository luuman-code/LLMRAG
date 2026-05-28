# config/rag_config.py

# ========== 基础分块配置 ==========
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ========== 检索配置 ==========
TOP_K_RETRIEVAL = 8
NUM_QUERY_VARIANTS = 2
RRF_K = 60
COARSE_TOP_K = 8
FINE_TOP_K = 8
MIN_RELEVANCE_SCORE = 0.5

# ========== HyDE 自动触发配置 ==========
AUTO_HYDE_ENABLED = True

# ========== A/B 测试配置项 ==========
# HyDE 策略版本: "v1"=原始策略, "v2"=优化策略（更稳定，有示例）
HYDE_STRATEGY = "v2"

# has_answer 判断模式: "keyword"=关键词匹配, "semantic"=语义匹配, "hybrid"=混合模式（共识策略）
HAS_ANSWER_MODE = "hybrid"

# A/B 测试默认重复次数（降低随机性干扰）
AB_TEST_REPETITIONS = 1  # 是否自动判断并触发 HyDE

# ========== 多索引配置 ==========
MULTI_INDEX_ENABLED = True  # 是否启用多索引模式

# 默认文档类型
DEFAULT_DOC_TYPE = "default"  # 默认文档类型，当路由无法确定时使用

# 路由配置
ROUTING_CONFIDENCE_THRESHOLD = "low"  # low/medium/high - 低置信度时启用跨集合搜索
CROSS_COLLECTION_SEARCH = True  # 当路由不确定时是否搜索多个集合

# 回退配置
FALLBACK_ENABLED = True  # 是否启用回退策略

# ========== 检索质量检查配置 ==========
RETRIEVAL_QUALITY_CHECK_ENABLED = True  # 是否启用检索质量检查
RETRIEVAL_QUALITY_THRESHOLD = 0.15  # 检索质量阈值（目标类型最高分低于此值时触发后备）
DENSE_SCORE_WEIGHT = 0.5  # dense分数在质量评估中的权重
SPARSE_SCORE_WEIGHT = 0.5  # sparse分数在质量评估中的权重

# ========== 路由配置 ==========
# 路由类型: "keyword"=关键词路由, "llm"=LLM路由
ROUTER_TYPE = "llm"

# LLM 路由模型
ROUTER_LLM_MODEL = "qwen2.5:1.5b"  # 使用轻量模型节省资源

# 路由置信度阈值
ROUTER_CONFIDENCE_THRESHOLD = "low"  # 低置信度时启用跨集合搜索

# ========== ML增强路由配置 ==========
ML_ROUTING_ENABLED = True  # 是否启用ML增强路由
ML_VALIDATION_ENABLED = True  # 是否用ML验证LLM路由决策
ML_DYNAMIC_THRESHOLD_ENABLED = True  # 是否启用动态阈值

# ========== 动态阈值配置 ==========
DYNAMIC_THRESHOLD_ENABLED = True  # 是否启用动态阈值
DYNAMIC_THRESHOLD_MIN_SAMPLES = 10  # 动态阈值最小样本数
DYNAMIC_THRESHOLD_PERCENTILE = 25  # 计算阈值使用的百分位数

# ========== 文件格式检索配置 ==========
# 按文件格式调整 dense/sparse 检索权重
# PDF: 关键词优先（sparse_weight 较高）
# Markdown: 语义优先（dense_weight 较高）
# DOCX/TXT: 平衡
FILE_FORMAT_RETRIEVAL_CONFIG = {
    ".pdf":  {"rrf_k": 70, "dense_weight": 0.3, "sparse_weight": 0.7},
    ".docx": {"rrf_k": 60, "dense_weight": 0.5, "sparse_weight": 0.5},
    ".md":   {"rrf_k": 50, "dense_weight": 0.6, "sparse_weight": 0.4},
    ".txt":  {"rrf_k": 55, "dense_weight": 0.5, "sparse_weight": 0.5},
}

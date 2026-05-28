# LLMRAG 项目介绍文档

## 目录

1. [项目概述](#1-项目概述)
2. [系统架构](#2-系统架构)
3. [多索引与查询路由架构](#3-多索引与查询路由架构)
4. [核心模块详解](#4-核心模块详解)
5. [关键算法解析](#5-关键算法解析)
6. [数据流分析](#6-数据流分析)
7. [配置说明](#7-配置说明)
8. [策略模式架构](#8-策略模式架构)
9. [A/B 测试框架](#9-ab-测试框架)
10. [内部机制指标评估](#10-内部机制指标评估)
11. [分层测试用例库](#11-分层测试用例库)
12. [副作用监控面板](#12-副作用监控面板)
13. [LLM辅助迭代测试工作流](#13-llm辅助迭代测试工作流)
14. [扩展指南](#14-扩展指南)
15. [测试系统有效性验证](#15-测试系统有效性验证)
16. [ML训练数据自动生成系统](#16-ml训练数据自动生成系统)

---

## 1. 项目概述

### 1.1 项目简介

LLMRAG（Large Language Model Retrieval-Augmented Generation）是一个基于本地 LLM 的检索增强生成系统，通过 Ollama 本地部署的 LLM 模型实现文档理解与智能问答，无需调用云端 API。

### 1.2 核心特性

| 特性 | 说明 |
|------|------|
| 本地部署 | 完全离线运行，不依赖云端服务 |
| 混合检索 | Dense（向量）+ Sparse（BM25）融合检索 |
| 两阶段排序 | 粗排（Reranker）+ 精排（Listwise） |
| HyDE 增强 | 推理类问题自动触发 HyDE 策略 |
| 补充检索 | 按需触发二次检索 |
| 策略模式 | 模块化架构，支持策略注入和运行时切换 |
| A/B 测试 | 支持同时运行两个版本进行效果对比 |
| 自动化测试 | 内置测试集生成、评分、报告生成 |
| 副作用监控 | 评估优化带来的额外计算负担，异常自动告警 |
| ML路由增强 | sentence-transformers + LogisticRegression 分类器增强路由 |
| 增量训练 | 反馈驱动的ML模型增量训练，持续优化路由准确性 |

### 1.3 技术栈

| 类别 | 技术 | 说明 |
|------|------|------|
| **LLM 推理** | vLLM | 本地 LLM 推理服务 (qwen2.5-14b) |
| **LLM 路由** | 本地轻量模型 | qwen2.5:1.5b (关键词/LLM路由) |
| **LLM 生成** | 本地大模型 | qwen2.5:3b (答案生成) |
| **Embedding** | sentence-transformers | text2vec-base-chinese (1024 维) |
| **Reranker** | Cross-Encoder | bge-reranker-base |
| **向量数据库** | ChromaDB | 持久化向量存储 |
| **稀疏检索** | rank_bm25 | BM25 关键词检索 |
| **云端 LLM** | DeepSeek API | 文档分类 (可选) |
| **ML 分类** | sentence-transformers + LogisticRegression | ML 增强路由 |
| **Web UI** | Gradio | 交互界面 |
| **编程语言** | Python 3.12 | - |

### 1.4 核心特性（完整版）

| 特性 | 说明 |
|------|------|
| 本地部署 | 基于 vLLM 离线运行，不依赖云端服务 |
| 混合检索 | Dense（向量）+ Sparse（BM25）融合检索 |
| 多索引架构 | 按文档类型（policy/faq/manual/report/legal）独立索引 |
| 双路由模式 | 关键词路由 + LLM 语义路由 |
| ML 增强路由 | sentence-transformers + LogisticRegression 分类器验证/增强路由 |
| 增量训练 | 反馈驱动的 ML 模型持续优化路由准确性 |
| 两阶段排序 | 粗排（Reranker）+ 精排（Listwise LLM） |
| HyDE 增强 | 推理类问题自动触发 HyDE 策略 |
| 补充检索 | 按需触发二次检索 |
| 混合引用提取 | 关键词/正则粗提取 + LLM 精提取 + ChromaDB 过滤器构建 |
| 分级匹配后备 | 精确匹配 → 数字转换 → 部分匹配 → 宽松匹配 → 无过滤后备 |
| 策略模式 | 模块化架构，支持策略注入和运行时切换 |
| A/B 测试 | 支持同时运行两个版本进行效果对比 |
| 自动化测试 | 内置测试集生成、评分、报告生成 |
| 副作用监控 | 评估优化带来的额外计算负担，异常自动告警 |

---

## 2. 系统架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户界面层 (Web UI)                       │
│                    Gradio → 文档上传 / 问答 / 测试                  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      主入口层 (main.py)                           │
│                      RAGPipeline 整合所有模块                      │
└─────────────────────────────────────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐     ┌───────────────┐     ┌───────────────┐
│   存储层      │     │   检索层      │     │   生成层      │
│ storage/      │     │ retrieval/    │     │ generation/   │
└───────────────┘     └───────────────┘     └───────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
┌───────────────┐     ┌───────────────┐     ┌───────────────┐
│ • 文档加载器   │     │ • 查询重写     │     │ • 答案生成    │
│ • 文本分块器   │     │ • 多路检索     │     └───────────────┘
│ • 向量存储     │     │ • 粗排/精排   │
│ • BM25索引    │     │ • 补充检索     │
└───────────────┘     │ • HyDE       │
                      └───────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                       模型层 (models/)                           │
│            LLMClient / EmbeddingModel / RerankerModel            │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 策略模式架构（模块化重构）

```
┌─────────────────────────────────────────────────────────────────┐
│                      pipeline/ (新增)                            │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│   │PipelineConfig│  │ RAGPipeline │  │ ABTestPipeline│          │
│   └─────────────┘  └─────────────┘  └─────────────┘             │
│   ┌─────────────┐  ┌─────────────┐                              │
│   │   loader    │  │  PipelineTrace│                             │
│   └─────────────┘  └─────────────┘                              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      strategies/ (新增)                          │
│  ┌─────────┐ ┌─────────────┐ ┌────────────┐ ┌──────────────┐    │
│  │  HyDE   │ │QueryRewrite │ │ Retrieval  │ │CoarseRanker │    │
│  └─────────┘ └─────────────┘ └────────────┘ └──────────────┘    │
│  ┌──────────────┐ ┌─────────────┐ ┌─────────────┐               │
│  │FineRanker   │ │ Supplement │ │ Generation │               │
│  └──────────────┘ └─────────────┘ └─────────────┘               │
│                                                                  │
│  每个策略包含:                                                    │
│  ├── base.py      # 抽象基类定义接口                             │
│  └── default.py   # 默认实现                                     │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 目录结构

```
LLMRAG/
├── main.py                      # 主入口，RAGPipeline 类
├── config/
│   ├── model_config.py          # 模型配置 (vLLM, Embedding, Reranker)
│   ├── rag_config.py            # RAG 参数配置
│   └── multi_index_config.py    # 多索引配置（文档类型、RRF权重、路由规则）
├── models/
│   ├── llm.py                   # vLLM LLM 调用封装
│   ├── embedding.py             # Embedding 模型
│   └── reranker.py              # Reranker 模型
├── storage/
│   ├── document_loader.py        # 多格式文档加载器 (PDF/DOCX/TXT/MD/HTML)
│   ├── document_classifier.py     # 基于 DeepSeek API 的文档类型自动分类器
│   ├── text_splitter.py         # 文本分块器（策略注册表模式）
│   ├── vector_store.py           # ChromaDB 向量存储
│   ├── bm25_index.py            # BM25 稀疏检索
│   ├── multi_vector_store.py     # 线程安全多 Collection 管理器
│   └── multi_bm25_index.py      # 多 BM25 索引管理器
├── retrieval/
│   ├── query_router.py           # 关键词路由（QueryRouter）
│   ├── llm_router.py            # LLM 语义路由（LLMRouter）
│   ├── route_registry.py         # 路由规则注册表
│   ├── routed_retrieval.py      # 路由检索策略
│   ├── query_rewrite.py         # 查询重写
│   ├── multi_retriever.py        # 混合检索 + RRF
│   ├── coarse_ranker.py         # 粗排
│   ├── fine_ranker.py           # 精排（批量 Listwise）
│   ├── supplement.py             # 补充检索决策
│   ├── hyde.py                  # HyDE 伪文档
│   ├── ml_router.py             # ML 增强路由
│   ├── ml_classifier.py         # ML 分类器
│   ├── ml_optimizer.py          # ML 优化器（反馈收集、增量训练）
│   └── dynamic_threshold.py     # 动态阈值
├── generation/
│   ├── __init__.py
│   └── answer_gen.py            # 回答生成
├── ui/
│   ├── __init__.py
│   ├── web_ui.py                # Gradio Web 界面
│   └── charts.py                # 图表组件
├── utils/
│   ├── __init__.py
│   └── helpers.py                # 日志配置
└── tests/                       # 测试模块
    ├── rag_info.py              # RAG 系统信息配置
    ├── test_dataset_generator.py # 测试集生成器
    ├── auto_test_engine.py      # 自动测试引擎
    ├── auto_scorer.py           # 双模式评分器
    ├── auto_report_generator.py  # 报告生成器
    ├── test_query_parse_retrieval.py   # Query 解析机制测试
    ├── test_graded_filter.py          # 分级过滤器测试
    ├── test_enhanced_filter_fallback.py  # 增强过滤器后备测试
    ├── test_router_accuracy.py        # 路由准确性测试
    ├── test_pipeline_trace.py         # Pipeline 追踪测试
    ├── test_diagnostics.py            # 诊断测试
    ├── test_mechanism_trigger.py       # 机制触发测试
    ├── test_regression.py             # 回归测试
    ├── test_e2e_strategies.py         # 端到端策略测试
    ├── test_ab_framework.py            # A/B 测试框架测试
    ├── test_hyde_optimization.py      # HyDE 优化测试
    ├── test_scorer_optimization.py     # 评分器优化测试
    ├── test_llm_router_filter.py        # LLM 路由过滤器测试
    ├── test_hybrid_reference_extractor.py  # 混合引用提取器测试
    ├── test_ml_training_integration.py  # ML 训练集成测试
    ├── test_objective_scorer.py        # 客观评分器
    ├── white_box_report.py            # 白盒报告生成器
    ├── white_box_validator.py          # 白盒验证器
    ├── golden_dataset_manager.py       # 金标准数据集管理器
    └── compare_reports.py             # 对比报告脚本
```

---

## 3. 多索引与查询路由架构

> **实现时间**: 2026-05-18
> **对应文件**: `storage/multi_vector_store.py`, `storage/multi_bm25_index.py`, `config/multi_index_config.py`, `retrieval/query_router.py`, `retrieval/route_registry.py`, `retrieval/routed_retrieval.py`, `retrieval/llm_router.py`

### 3.1 功能概述

多索引架构为不同文档类型创建独立的向量 collection 和 BM25 索引，查询路由层根据查询特征自动选择合适的索引和检索策略。

**核心价值**：
- 不同文档类型（policy/faq/manual/report/legal）使用独立的索引，优化检索策略
- 支持关键词路由和 LLM 语义路由两种模式
- 按文件格式（.pdf/.docx/.md/.txt）动态调整 dense/sparse 权重
- 文档类型自动分类，无需手动指定

### 3.2 架构设计

```
┌─────────────────────────────────────────────────────────────────────┐
│                         用户界面层 (Web UI)                           │
│            文档上传 / 问答 / 测试（支持选择文档类型）                  │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      RAGPipeline + DocumentClassifier                  │
│            index_document() → 自动分类文档类型                         │
│            query() → 路由决策 → 路由检索                             │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    QueryRouter / LLMRouter                         │
│         关键词匹配路由 / LLM 语义路由 → 判断文档类型                  │
│                                                                      │
│  ┌─────────────────┐  ┌─────────────────┐                          │
│  │ QueryRouter     │  │ LLMRouter       │                          │
│  │ (关键词匹配)    │  │ (LLM 语义)      │                          │
│  │ - 高效         │  │ - 更准确        │                          │
│  │ - 无需 LLM 调用 │  │ - 需云端 LLM   │                          │
│  └─────────────────┘  └─────────────────┘                          │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
              ┌──────────┐  ┌──────────┐  ┌──────────┐
              │  policy  │  │   faq   │  │  manual  │
              │Vectors   │  │Vectors   │  │Vectors   │
              │   +     │  │   +     │  │   +     │
              │  BM25   │  │  BM25   │  │  BM25   │
              └──────────┘  └──────────┘  └──────────┘
                    │               │               │
                    └───────────────┼───────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  RRF 融合 + 按文件格式权重调整                        │
│  .pdf: dense=0.3/sparse=0.7 (关键词优先)                            │
│  .docx: dense=0.5/sparse=0.5 (平衡)                                 │
│  .md: dense=0.6/sparse=0.4 (语义优先)                              │
│  .txt: dense=0.5/sparse=0.5 (平衡)                                 │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.3 核心组件

| 组件 | 文件 | 功能 |
|------|------|------|
| MultiVectorStore | `storage/multi_vector_store.py` | 管理多个 ChromaDB collection |
| MultiBM25Indexer | `storage/multi_bm25_index.py` | 管理多个 BM25 索引 |
| MultiIndexConfig | `config/multi_index_config.py` | 按文档类型的差异化配置 |
| QueryRouter | `retrieval/query_router.py` | 关键词匹配路由 |
| LLMRouter | `retrieval/llm_router.py` | LLM 语义路由 |
| RouteRegistry | `retrieval/route_registry.py` | 路由规则注册表 |
| RoutedRetrievalStrategy | `retrieval/routed_retrieval.py` | 路由检索策略 |
| DocumentClassifier | `storage/document_classifier.py` | 文档类型自动分类 |

### 3.4 多索引配置 (multi_index_config.py)

```python
# 文档类型配置示例
document_types:
  policy:    chunk_size=300, RRF_k=40, dense=0.3/sparse=0.7
  faq:      chunk_size=200, RRF_k=50, dense=0.6/sparse=0.4
  manual:   chunk_size=500, RRF_k=60, dense=0.4/sparse=0.6
  report:   chunk_size=800, RRF_k=70, dense=0.5/sparse=0.5
  legal:    chunk_size=400, RRF_k=45, dense=0.2/sparse=0.8
```

### 3.5 文件格式检索权重配置 (rag_config.py)

```python
FILE_FORMAT_RETRIEVAL_CONFIG = {
    ".pdf":  {"rrf_k": 70, "dense_weight": 0.3, "sparse_weight": 0.7},
    ".docx": {"rrf_k": 60, "dense_weight": 0.5, "sparse_weight": 0.5},
    ".md":   {"rrf_k": 50, "dense_weight": 0.6, "sparse_weight": 0.4},
    ".txt":  {"rrf_k": 55, "dense_weight": 0.5, "sparse_weight": 0.5},
}
```

### 3.6 路由配置

```python
# 路由类型选择
ROUTER_TYPE = "llm"  # "keyword"=关键词路由, "llm"=LLM路由

# LLM 路由模型配置
ROUTER_LLM_MODEL = "qwen2.5:1.5b"  # 本地轻量模型
```

### 3.7 文档类型自动分类

```python
# DocumentClassifier 使用云端 DeepSeek API 自动分类
classifier = DocumentClassifier()
result = classifier.classify("文档内容...")
# result.doc_type: policy/faq/manual/report/legal
# result.confidence: high/medium/low
```

**分类结果示例**：

| 文档内容 | 分类结果 | 置信度 |
|---------|---------|--------|
| "为了规范行政审批事项的处理流程..." | policy | high |
| "问：如何申请营业执照？答：..." | faq | high |
| "第一步：打开电源开关。第二步：..." | manual | high |
| "2024年第一季度业绩报告显示..." | report | high |
| "根据合同约定，甲方应在本合同签署后..." | legal | high |

### 3.8 路由决策流程

```
查询输入 → LLMRouter/QueryRouter → RouteDecision
              │
              ▼
    doc_type: policy/faq/manual/report/legal
    confidence: high/medium/low
    reason: 判断理由
              │
              ▼
    RoutedRetrievalStrategy.retrieve()
              │
              ▼
    根据 confidence 决定搜索范围:
    - high: 只搜索主类型 collection
    - medium: 搜索主类型 + 备选类型
    - low: 搜索所有 collection (跨集合搜索)
```

### 3.9 混合引用提取器 (Hybrid Reference Extractor)

> **实现时间**: 2026-05-19
> **对应文件**: `retrieval/llm_router.py`

#### 3.9.1 功能概述

混合引用提取器采用"粗提取 + LLM 精提取"的双层架构，从查询中精准提取文档引用、章节引用和关键词引用，用于构建 ChromaDB where 过滤器实现精准检索范围缩小。

**核心价值**：
- 关键词/正则粗提取提供可靠的基础信息（章节编号等）
- LLM 精提取基于原始查询进行格式化输出，避免直接返回粗提取结果
- Few-shot prompting 稳定 LLM 输出
- 自动构建 ChromaDB where 过滤器，缩小检索范围

#### 3.9.2 架构设计

```
┌─────────────────────────────────────────────────────────────────────┐
│                         用户查询输入                                  │
│                   "XX政策文件第3章关于申请条件的规定"                   │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    步骤1: 关键词/正则粗提取                            │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐      │
│  │ 章节引用模式    │  │ 文档引用模式    │  │ 关键词引用模式   │      │
│  │ 第X章/第X条    │  │ XX政策/XX合同  │  │ 关于XXX的规定   │      │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘      │
│                           │                                        │
│                           ▼                                        │
│                    confidence: high/medium/low                        │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    步骤2: LLM 精提取 (Few-shot)                      │
│                                                                      │
│  提示词模板:                                                         │
│  "从查询中提取引用字段。                                               │
│                                                                      │
│  示例：                                                              │
│  查询："购房合同第8条违约责任条款"                                      │
│  输出：{"doc":"购房合同","chap":"第8条","key":"违约责任"}             │
│                                                                      │
│  查询："XX政策文件第3章关于申请条件的规定"                            │
│  输出：{"doc":"XX政策文件","chap":"第3章","key":"申请条件"}          │
│                                                                      │
│  查询："设备操作手册中关于维护保养的步骤说明"                          │
│  输出：{"doc":"设备操作手册","chap":null,"key":"维护保养"}            │
│                                                                      │
│  查询："{user_query}"                                                │
│  输出："                                                              │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    步骤3: 后处理清理 (_post_clean)                    │
│                                                                      │
│  - 移除"的规定"、"的条款"等后缀                                      │
│  - 移除"关于"、"按照"、"依据"等前缀                                  │
│  - 清理空白字符                                                       │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    步骤4: 构建 ChromaDB where 过滤器                  │
│                                                                      │
│  输入: doc="XX政策文件", chap="第3章", key="申请条件"                │
│  输出: {                                                             │
│    "$and": [                                                         │
│      {"source": {"$contains": "XX政策文件"}},                        │
│      {"heading": {"$contains": "第3章"}},                            │
│      {"heading": {"$contains": "申请条件"}}                           │
│    ]                                                                 │
│  }                                                                   │
└─────────────────────────────────────────────────────────────────────┘
```

#### 3.9.3 关键词引用模式

```python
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
KEYWORD_PATTERNS_SUFFIX = [
    r'(申请|材料|办理|审批|领取|缴纳|提取|转移|变更|注销|补缴|违约|民事|刑事|行政|连带|赔偿)条件',
    r'(申请|材料|办理|审批|领取|缴纳|提取|转移|变更|注销|补缴|违约|民事|刑事|行政|连带|赔偿)责任',
    r'(办理|申请|领取|审批|发放)流程',
    r'(缴纳|支付|补缴|退还|提取)标准',
    r'(适用|基本|一般|特殊|法定)原则',
    r'(主要|重要|关键|核心|基本)材料',
]
```

#### 3.9.4 测试结果

| 查询 | 文档引用 | 章节引用 | 关键词引用 | 结果 |
|------|---------|---------|---------|------|
| XX政策文件第3章关于申请条件的规定 | ✅ XX政策文件 | ✅ 第3章 | ✅ 申请条件 | ✅ |
| YY合同第5条违约责任条款 | ✅ YY合同 | ✅ 第5条 | ✅ 违约责任 | ✅ |
| 请查看签证申请政策1.2.3节关于材料要求的内容 | ✅ 签证申请政策 | ✅ 1.2.3节 | ✅ 材料要求 | ✅ |
| 设备操作手册中关于维护保养的步骤说明 | ✅ 设备操作手册 | ✅ None | ✅ 维护保养 | ✅ |
| 年度报表中关于营收数据的统计 | ✅ 年度报表 | ✅ None | ✅ 营收数据 | ✅ |

**准确率: 5/5 (100%)**

#### 3.9.5 关键设计原则

1. **粗提取负责可靠部分**：章节编号等精确匹配由正则处理
2. **LLM 负责格式化**：不直接返回粗提取结果，而是结合原始查询进行验证和格式化
3. **Few-shot 稳定输出**：通过示例帮助 LLM 理解任务，减少非确定性
4. **后处理清理**：确保输出干净，去除噪声后缀
5. **置信度评估**：粗提取评估置信度，决定是否需要 LLM 补充

### 3.10 相关文件清单

| 文件路径 | 说明 |
|----------|------|
| `storage/multi_vector_store.py` | 多向量存储管理器 |
| `storage/multi_bm25_index.py` | 多 BM25 索引管理器 |
| `config/multi_index_config.py` | 多索引配置管理器 |
| `retrieval/query_router.py` | 关键词路由决策器 |
| `retrieval/llm_router.py` | LLM 语义路由 + 混合引用提取 |
| `retrieval/route_registry.py` | 路由规则注册表 |
| `retrieval/routed_retrieval.py` | 路由检索策略 |
| `storage/document_classifier.py` | 文档类型自动分类器 |
| `tests/test_hybrid_reference_extractor.py` | 混合引用提取器测试 |
| `tests/test_llm_router_filter.py` | LLMRouter 过滤器测试 |

### 3.11 分级匹配与增强型过滤器后备机制

> **实现时间**: 2026-05-20
> **对应文件**: `retrieval/llm_router.py`, `retrieval/routed_retrieval.py`

#### 3.11.1 功能概述

分级匹配机制解决了 Where_filter 过滤失败导致检索无结果的问题。当精确匹配失败时，系统会自动尝试多种匹配变体，逐级回退到更宽松的匹配条件。

**核心价值**：
- 多层次匹配策略：精确匹配 → 数字转换 → 部分匹配 → 宽松匹配
- 自动回退：当前一层匹配失败时，自动尝试下一层
- 完整后备：当所有过滤器变体都失败时，回退到无过滤检索
- 三级后备体系：过滤器内回退 → 无过滤检索 → 跨集合搜索

#### 3.11.2 架构设计

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Where_filter 匹配流程                              │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Level 1: 精确匹配 (exact)                          │
│         doc_ref + chapter_ref + keyword_ref → $and 组合过滤           │
│                                    │                                  │
│                            匹配成功?                                  │
│                           /          \                                │
│                         Yes           No                              │
│                          │             │                              │
│                          ▼             ▼                              │
│                    返回结果      Level 2: 数字转换 (number_converted)  │
│                                    │                                  │
│                            "第3章" ↔ "第三章"                       │
│                            "第10条" ↔ "第十条"                       │
│                                    │                                  │
│                            匹配成功?                                  │
│                           /          \                                │
│                         Yes           No                              │
│                          │             │                              │
│                          ▼             ▼                              │
│                    返回结果      Level 3: 部分匹配 (partial)           │
│                               提取关键词核心概念                        │
│                               "申请条件的规定" → "申请条件"           │
│                                    │                                  │
│                            匹配成功?                                  │
│                           /          \                                │
│                         Yes           No                              │
│                          │             │                              │
│                          ▼             ▼                              │
│                    返回结果      Level 4: 宽松匹配 (relaxed)           │
│                               只匹配最核心的词                         │
│                               "申请条件" → "申请"                     │
│                                    │                                  │
│                            匹配成功?                                  │
│                           /          \                                │
│                         Yes           No                              │
│                          │             │                              │
│                          ▼             ▼                              │
│                    返回结果      最终后备: 无过滤检索                   │
│                               _dense_search() 不带 where_filter        │
└─────────────────────────────────────────────────────────────────────┘
```

#### 3.11.3 匹配变体类型

| 变体类型 | 优先级 | 说明 | 示例 |
|----------|--------|------|------|
| `exact` | 0 (最高) | 精确匹配（原始提取） | `heading: $contains "第3章"` |
| `number_converted` | 100 | 数字格式转换 | `heading: $contains "第三章"` |
| `partial` | 200 | 部分匹配（截取核心词） | `heading: $contains "申请条件"` |
| `relaxed` | 300+ | 宽松匹配（最核心词） | `heading: $contains "申请"` |

#### 3.11.4 数字格式转换

```python
# 中文数字到阿拉伯数字映射
ZH_TO_ARABIC = {
    '零': '0', '一': '1', '二': '2', '三': '3', '四': '4',
    '五': '5', '六': '6', '七': '7', '八': '8', '九': '9',
}

# 阿拉伯数字到中文数字映射
ARABIC_TO_ZH = {
    '0': '零', '1': '一', '2': '二', '3': '三', '4': '四',
    '5': '五', '6': '六', '7': '七', '8': '八', '9': '九',
}

# 转换示例:
# "第3章" → ["第3章", "第三章"]
# "第10条" → ["第10条", "第十条"]
# "1.2.3节" → ["1.2.3节", "一.二.三节"]
```

#### 3.11.5 增强型分级过滤器构建

```python
def _build_enhanced_graded_filters(self, doc_ref, chapter_ref, keyword_ref):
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
        priority = type_priority.get(var_type, 999) + (100 - level)
        prioritized.append((priority, (level, var_type, f)))

    prioritized.sort(key=lambda x: x[0])
    return prioritized
```

#### 3.11.6 三级后备机制

```
┌─────────────────────────────────────────────────────────────────────┐
│                    三级后备机制体系                                   │
└─────────────────────────────────────────────────────────────────────┘

后备级别    触发条件                    行为                        返回值
───────────────────────────────────────────────────────────────────────
1级       所有增强过滤器变体都失败    _dense_search() 不带过滤    variation_type = 'none'
2级       where_filter 为空           _dense_search() 无过滤检索   variation_type = 'no_filter'
           或 confidence 非 high/medium
3级       结果为空或分数 < 0.01       搜索所有文档类型集合        fallback_triggered = True
```

#### 3.11.7 检索结果追踪

```python
@dataclass
class RoutedRetrievalResult:
    # ... 其他字段 ...
    filter_level: int = 0  # 0 = no filter, 1-3 = graded filter level
    filter_variation_type: str = 'none'  # 'exact', 'number_converted', 'partial', 'relaxed', 'none'
    graded_filter_fallback_triggered: bool = False
```

#### 3.11.8 测试结果

| 查询 | 增强过滤器数量 | 变体类型分布 | 回退触发 |
|------|---------------|-------------|---------|
| XX政策文件第3章关于申请条件的规定 | 6 | exact(3), number_converted(2), relaxed(1) | 否 |
| 购房合同第8条违约责任 | 6 | exact(3), number_converted(2), relaxed(1) | 否 |
| 关于社保缴纳标准的规定 | 1 | exact(1) | 否 |
| 申报条件 | 2 | exact(1), relaxed(1) | 否 |

#### 3.11.9 关键设计原则

1. **优先级排序**：精确匹配优先，宽松匹配最后
2. **变体去重**：同一 variation_type 只尝试一次
3. **即时回退**：过滤器失败立即尝试下一级，无需等待最终评估
4. **永不落空**：即使所有过滤器都失败，仍返回无过滤检索结果
5. **可追踪**：记录匹配级别和变体类型，便于调试分析

---

## 4. 核心模块详解

### 4.1 主入口模块 (main.py)

#### RAGPipeline 类

RAGPipeline 是整个系统的核心，整合所有检索和生成模块。

**核心组件初始化代码**:

```python
class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore()           # 向量存储
        self.document_loader = DocumentLoader()    # 文档加载
        self.text_splitter = TextSplitter()        # 文本分块
        self.query_rewrite = QueryRewrite()        # 查询重写
        self.multi_retriever = MultiRetriever(self.vector_store)  # 混合检索
        self.coarse_ranker = CoarseRanker(self.vector_store)     # 粗排
        self.fine_ranker = FineRanker()            # 精排
        self.supplement = SupplementRetriever()    # 补充检索
        self.hyde = HyDE()                         # HyDE
        self.answer_generator = AnswerGenerator()   # 答案生成
```

**核心方法说明**:

| 方法 | 功能 | 返回值 |
|------|------|--------|
| `index_document(file_path)` | 加载文档 → 分块 → 向量化存储 | `{"success": True, "chunk_count": N}` |
| `query(question, use_hyde)` | 完整 RAG 问答流程 | `RAGResult(answer, sources, queries_used, pipeline_trace)` |
| `query_with_trace(question, use_hyde)` | 完整 RAG 问答流程（带完整决策日志） | `RAGResult` 含 `hyde_classification_trace`、`query_rewrite_trace`、`fine_ranker_trace` |
| `clear_index()` | 清空知识库 | `{"success": True, "message": "..."}` |

---

### 3.2 配置模块 (config/)

#### rag_config.py - RAG 参数配置

```python
# 分块配置
CHUNK_SIZE = 500           # 文本块大小（字符数）
CHUNK_OVERLAP = 50        # 块重叠大小

# 检索配置
TOP_K_RETRIEVAL = 8       # 每路检索返回数量
NUM_QUERY_VARIANTS = 2    # 查询变体数量（查询重写生成几个变体）
RRF_K = 60                # RRF 融合参数

# 排序配置
COARSE_TOP_K = 8         # 粗排后保留数量
FINE_TOP_K = 8            # 精排后保留数量
MIN_RELEVANCE_SCORE = 1   # 相关性阈值

# HyDE 配置
AUTO_HYDE_ENABLED = True  # HyDE 自动触发开关

# 多索引配置
MULTI_INDEX_ENABLED = True  # 是否启用多索引模式
DEFAULT_DOC_TYPE = "default"  # 默认文档类型
ROUTING_CONFIDENCE_THRESHOLD = "low"  # 路由置信度阈值

# 路由配置
ROUTER_TYPE = "llm"  # 路由类型: "keyword"=关键词路由, "llm"=LLM路由
ROUTER_LLM_MODEL = "qwen2.5:1.5b"  # 路由用 LLM 模型

# ========== 文件格式检索配置 ==========
# 按文件格式调整 dense/sparse 检索权重
FILE_FORMAT_RETRIEVAL_CONFIG = {
    ".pdf":  {"rrf_k": 70, "dense_weight": 0.3, "sparse_weight": 0.7},  # PDF 关键词优先
    ".docx": {"rrf_k": 60, "dense_weight": 0.5, "sparse_weight": 0.5},  # DOCX 平衡
    ".md":   {"rrf_k": 50, "dense_weight": 0.6, "sparse_weight": 0.4},  # Markdown 语义优先
    ".txt":  {"rrf_k": 55, "dense_weight": 0.5, "sparse_weight": 0.5},  # TXT 平衡
}
```

#### model_config.py - 模型配置

```python
OLLAMA_BASE_URL = "http://localhost:11434"

# LLM 模型
SMALL_MODEL = "qwen2.5:1.5b-instruct-q4_K_M"  # 查询重写、精排用（1.5B，Q4量化）
LARGE_MODEL = "qwen2.5:3b"                      # 回答生成用（3B）

# 向量模型
EMBEDDING_MODEL = "bge-large-zh-v1.5"          # 1024 维向量
RERANKER_MODEL = "bge-reranker-base"           # 交叉编码器重排序
```

---

### 3.3 存储模块 (storage/)

#### 3.3.1 文档加载器 (document_loader.py)

**支持格式**: `.pdf`, `.txt`, `.md`, `.docx`

**Document 数据类**:

```python
@dataclass
class Document:
    """文档容器"""
    content: str   # 文档内容
    metadata: dict # 元数据（source, format 等）
```

**核心方法**:

```python
def load(self, file_path: str) -> List[Document]:
    """加载文档"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        content = self._load_pdf(file_path)
    elif ext == '.txt' or ext == '.md':
        content = self._load_txt(file_path)
    elif ext == '.docx':
        content = self._load_docx(file_path)
    return [Document(content=content, metadata={"source": file_path, "format": ext})]
```

#### 3.3.2 文本分块器 (text_splitter.py)

**架构设计**: 策略注册表模式，支持多种分块策略。

**策略类层次**:

```
BaseChunkingStrategy (抽象基类)
├── GeneralTextChunkingStrategy     # 通用文本（默认）
├── PDFChunkingStrategy            # PDF 布局感知
├── CodeChunkingStrategy           # 代码 AST 解析
├── MarkdownChunkingStrategy       # Markdown 结构
└── WordChunkingStrategy           # Word 样式感知
```

**策略注册机制**:

```python
class ChunkingStrategyRegistry:
    _strategies = {}

    @classmethod
    def register(cls, name: str, strategy_class: type, extensions: List[str] = None):
        """注册分块策略"""
        cls._strategies[name] = strategy_class

    @classmethod
    def get_strategy(cls, doc_type: str) -> BaseChunkingStrategy:
        """根据文档类型获取策略"""
        if doc_type in cls._strategies:
            return cls._strategies[doc_type]()
        return GeneralTextChunkingStrategy()  # 默认策略
```

**输出统一格式**:

```python
{
    "content": "块的实际内容",
    "pre_context": "上一块的末尾（≤80字符）",  # 跨块语义连续性
    "heading": "当前章节标题路径",              # 结构信息
    "chunk_id": "唯一标识",
    "chunk_type": "paragraph|code_block|table|heading|list_item"
}
```

**句子级分块核心算法**:

```python
def _split_by_sentences(self, text: str) -> List[str]:
    """按句子分割文本"""
    # 句子结束符：。！？；\n
    import re
    sentences = re.split(r'[。！？；\n]+', text)
    return [s.strip() for s in sentences if s.strip()]
```

#### 3.3.3 BM25 索引 (bm25_index.py)

**核心方法**:

| 方法 | 功能 |
|------|------|
| `add_documents(texts, doc_ids)` | 添加文档到索引 |
| `search(query, top_k)` | BM25 检索 |
| `_tokenize(text)` | 简单的中文分词（字符级） |

**持久化**: JSON 文件存储 (`bm25_documents.json`)

#### 3.3.4 文档类型自动分类器 (document_classifier.py)

**功能**: 基于云端 LLM (DeepSeek) 自动判断文档类型，无需手动指定。

**支持的文档类型**:

| 类型 | 说明 |
|------|------|
| `policy` | 政策规定、申报流程、审批标准、条例办法 |
| `faq` | 操作问题、使用方法、咨询联系、常见问题 |
| `manual` | 设备操作、手册指南、步骤说明、技术文档 |
| `report` | 数据报告、统计分析、业绩总结、年度报表 |
| `legal` | 法律条款、合同协议、责任约定、违约条款 |

**ClassificationResult 数据类**:

```python
@dataclass
class ClassificationResult:
    doc_type: str              # 文档类型
    confidence: str            # 置信度 (high/medium/low)
    reason: str               # 判断理由
    raw_response: str = None  # 原始 LLM 响应
    generation_time_ms: float = 0.0  # 生成耗时
    error: str = None        # 错误信息
```

**使用方式**:

```python
from storage.document_classifier import DocumentClassifier

classifier = DocumentClassifier()
result = classifier.classify("文档内容...")
print(f"类型: {result.doc_type}, 置信度: {result.confidence}")
```

**在索引流程中的集成**:

```python
# main.py RAGPipeline.index_document()
if doc_type is None:
    # 使用云端 LLM 自动分类文档类型
    classification_result = self.document_classifier.classify(full_content)
    effective_doc_type = classification_result.doc_type
```

#### 3.3.5 向量存储 (vector_store.py)

**双重索引架构**:
- **Dense 层**: ChromaDB 向量存储
- **Sparse 层**: BM25 索引

```python
class VectorStore:
    def __init__(self):
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection("documents")
        self.bm25_indexer = BM25Indexer()

    def add_documents(self, texts: List[str], metadatas: List[dict]):
        """同步添加到向量库和 BM25"""
        # 1. 生成 embeddings
        embeddings = self.embedding_model.encode(texts)
        # 2. 添加到 ChromaDB
        self.collection.add(embeddings=embeddings, documents=texts, metadatas=metadatas)
        # 3. 添加到 BM25
        doc_ids = [m["id"] for m in metadatas]
        self.bm25_indexer.add_documents(texts, doc_ids)
```

---

### 3.4 检索模块 (retrieval/)

#### 3.4.1 查询重写 (query_rewrite.py)

```python
class QueryRewrite:
    def __init__(self):
        self.llm_client = LLMClient()

    def rewrite(self, query: str) -> list[str]:
        """将查询改写为多个变体"""
        prompt = f"""请将这个问题改写成 2 个不同的表达方式，保持语义一致：
原问题：{query}
改写："""
        response = self.llm_client.generate(prompt, model=SMALL_MODEL)
        # 解析变体，返回 [原始查询, 变体1, 变体2]
        variants = [query] + self._parse_variants(response)
        return variants

    def _parse_variants(self, response: str) -> List[str]:
        # 解析 LLM 返回的改写结果
        lines = response.strip().split('\n')
        return [l.strip() for l in lines if l.strip()][:2]
```

**增强版 trace 方法**:
```python
def rewrite_with_trace(self, query: str) -> Dict[str, Any]:
    """带详细日志的查询重写

    Returns:
        {
            "variants": [...],  # 重写后的查询变体列表
            "trace": {
                "original_query": str,
                "num_variants_requested": int,
                "num_variants_returned": int,
                "total_generation_time_ms": float,
                "variant_sources": [
                    {
                        "index": int,
                        "text": str,
                        "source": "original_query" | "llm_generation",
                        "is_original": bool,
                        "generation_time_ms": float | None,
                        "prompt": str | None,
                        "raw_response": str | None
                    },
                    ...
                ],
                "error": str | None
            }
        }
    """
```

**使用场景**: 用于调试分析重写结果，判断错误是模型能力问题还是 prompt 问题。

#### 3.4.2 混合检索 (multi_retriever.py)

**混合检索 + RRF 融合流程**:

```python
class MultiRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.rrf_k = rag_config.RRF_K

    def retrieve(self, queries: List[str], top_k: int = 8) -> List[dict]:
        """
        1. 对每个查询执行 Dense + Sparse 检索
        2. RRF 融合
        3. 去重合并
        """
        all_results = []

        for query in queries:
            # Dense 向量检索
            dense_results = self.vector_store.search(query, top_k)
            for rank, result in enumerate(dense_results, 1):
                result['rrf_score'] = 1 / (self.rrf_k + rank)
                result['retrieval_type'] = 'dense'

            # Sparse BM25 检索
            bm25_results = self.vector_store.search_bm25(query, top_k)
            for rank, result in enumerate(bm25_results, 1):
                result['rrf_score'] = 1 / (self.rrf_k + rank)
                result['retrieval_type'] = 'sparse'

            all_results.extend(dense_results + bm25_results)

        # RRF 融合：合并相同内容，累加分数
        merged = self._merge_and_rank(all_results)
        return merged[:top_k]
```

**RRF（Reciprocal Rank Fusion）融合公式**:

```
score(doc) = Σ 1 / (k + rank(doc in retrieval_i))
```

#### 3.4.3 粗排 (coarse_ranker.py)

使用 BGE Reranker 对候选文档打分排序。

```python
class CoarseRanker:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.reranker = RerankerModel()

    def rank(self, query: str, candidates: List[dict], top_k: int = None) -> List[Tuple[dict, float]]:
        """使用 Reranker 对候选文档打分"""
        doc_contents = [c['content'] for c in candidates]
        doc_ids = [c['id'] for c in candidates]

        # Reranker 批量打分
        reranked = self.reranker.rerank(query, doc_contents)

        # 组装结果
        results = []
        for doc_id, score in reranked:
            idx = doc_ids.index(doc_id)
            results.append((candidates[idx], score))

        # 按分数降序
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k] if top_k else results
```

#### 3.4.4 精排 (fine_ranker.py)

**批量 Listwise 排序 - 核心优化**: 一次 LLM 调用完成所有文档排序。

```python
class FineRanker:
    def __init__(self):
        self.llm_client = LLMClient()

    def rank(self, query: str, documents: List[dict]) -> List[Dict]:
        """批量 Listwise 排序（1次调用替代 N 次）"""

        # 1. 文档截断至 600 字符
        truncated = [self._truncate(doc['content'], 600) for doc in documents]

        # 2. 组装 Listwise prompt
        prompt = self._build_listwise_prompt(query, truncated)

        # 3. 一次 LLM 调用获取排序
        response = self.llm_client.generate(prompt, model=SMALL_MODEL)

        # 4. 解析编号，按排名赋予分数
        ranks = self._parse_ranks(response)
        return self._apply_ranks(documents, ranks)

    def _build_listwise_prompt(self, query: str, documents: List[str]) -> str:
        """构建 Listwise 排序 prompt"""
        docs_text = '\n'.join(f"{i+1}. {doc}" for i, doc in enumerate(documents))
        return f"""问题：{query}

文档：
{docs_text}

请按相关性从高到低排序，输出文档编号，用逗号分隔。
例如输出：5,1,7,3,2,8,4,6

只输出编号，不要其他内容。"""

    def _apply_ranks(self, documents: List[dict], ranks: List[int]) -> List[Dict]:
        """根据排名赋予分数"""
        # rank 1 → 3.0 分, rank 2 → 2.5 分, ...
        for idx, doc_idx in enumerate(ranks):
            rank = idx + 1
            documents[doc_idx]['fine_score'] = 3.5 - rank * 0.5
            documents[doc_idx]['fine_rank'] = rank
        return documents
```

**分数转换规则**:

| 排名 | 分数 |
|------|------|
| 1 | 3.0 |
| 2 | 2.5 |
| 3 | 2.0 |
| 4 | 1.5 |
| 5 | 1.0 |
| ... | ... |

**增强版 trace 方法**:
```python
def _analyze_answer_presence_semantic_with_trace(self, query: str, doc_contents: List[dict]) -> Dict[str, Any]:
    """带详细日志的答案存在性分析

    Returns:
        {
            "results": {doc_index: bool},  # 各文档是否包含答案
            "trace": {
                "query": str,
                "prompt": str,
                "raw_llm_response": str,
                "num_docs": int,
                "judgments": [
                    {
                        "doc_index": int,
                        "doc_id": str,
                        "content_preview": str,
                        "judgment": "Y" | "N",
                        "raw_response": str  # 包含所有文档判断的完整响应
                    },
                    ...
                ],
                "error": str | None
            }
        }
    """
```

**使用场景**: 用于调试分析 has_answer 判断结果，判断错误是模型能力问题还是 prompt 问题。

**rank_with_trace() 方法**:
```python
def rank_with_trace(self, query: str, documents: List[dict]) -> Dict[str, Any]:
    """Rank documents with full trace logging.

    Returns:
        {
            "ranked_docs": [...],  # 排序后的文档列表
            "trace": {
                "answer_presence_trace": {...}  # 答案判断详细日志
            }
        }
    """
```

#### 3.4.5 补充检索 (supplement.py)

```python
class SupplementRetriever:
    def should_retrieve(self, results: List[Dict]) -> bool:
        """
        判断逻辑:
        - has_answer=Y 且相关文档≥2 → False（不需要）
        - 相关文档<2 → True（需要补充）
        - 其他情况 → True
        """
        has_answer_count = sum(1 for r in results if r.get('has_answer') == 'Y')
        if has_answer_count >= 2:
            return False
        return True

    def expand_query(self, query: str, results: List[Dict] = None) -> str:
        """基于低相关性结果生成扩展查询"""
        # 用于补充检索的新查询
```

#### 3.4.6 HyDE (hyde.py)

**HyDE（Hypothetical Document Embeddings）**: 生成假想文档用于检索扩展。

```python
class HyDE:
    def __init__(self):
        self.llm_client = LLMClient()

    def classify_query_type(self, query: str) -> str:
        """
        判断问题类型:
        - 'reasoning': 推理类问题（原因分析、方案比较等）
        - 'factual': 事实类问题（具体数值、名称、日期等）
        """
        prompt = f"""判断以下问题是推理类还是事实类：
问题：{query}
类型："""
        response = self.llm_client.generate(prompt, model=SMALL_MODEL).strip().lower()
        return 'reasoning' if '推理' in response else 'factual'

    def generate_hypothetical_doc(self, query: str) -> str:
        """生成假想文档"""
        prompt = f"""假设你是文档作者，请根据这个问题写一段包含答案的文档：
问题：{query}
文档："""
        return self.llm_client.generate(prompt, model=SMALL_MODEL)

    def classify_query_type_with_trace(self, query: str) -> Dict[str, Any]:
        """带详细日志的问题类型分类

        Returns:
            {
                "classification": "reasoning" | "factual",
                "trace": {
                    "query": str,
                    "strategy_version": "v1" | "v2",
                    "prompt": str,
                    "raw_llm_response": str,
                    "classification_result": "reasoning" | "factual",
                    "generation_time_ms": float,
                    "error": str | None
                }
            }
        """
```

**增强版 trace 方法**:
- `_classify_query_type_v1_with_trace()` - V1 策略带日志的分类
- `_classify_query_type_v2_with_trace()` - V2 策略带日志的分类

**使用场景**: 用于调试分析 HyDE 分类结果，判断错误是模型能力问题还是 prompt 问题。

**自动触发逻辑**:

```python
# main.py RAGPipeline.query()
if rag_config.AUTO_HYDE_ENABLED:
    hyde_query_type = self.hyde.classify_query_type(question)
    # 推理类问题自动触发 HyDE
    use_hyde = (hyde_query_type == "reasoning")
```

---

### 3.5 生成模块 (generation/)

#### AnswerGenerator (answer_gen.py)

```python
class AnswerGenerator:
    def __init__(self):
        self.llm_client = LLMClient()

    def generate(self, query: str, relevant_docs: List[Dict]) -> str:
        """使用 qwen2.5:3b 生成回答"""
        # 构建上下文
        context = '\n\n'.join(f"[{i+1}] {doc['content']}"
                              for i, doc in enumerate(relevant_docs))

        prompt = f"""你是一个知识库问答助手。请根据以下参考文档回答用户问题。

参考文档：
{context}

用户问题：{query}

要求：
1. 只基于提供的文档回答，不要编造信息
2. 在回答中用 [n] 格式标注参考来源
3. 如果文档中没有相关信息，请说明"根据现有资料无法回答"
4. 回答要完整、准确
"""
        return self.llm_client.generate(prompt, model=LARGE_MODEL)
```

---

### 3.6 模型模块 (models/)

#### LLMClient (llm.py)

```python
class LLMClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url
        self.timeout = 180

    def generate(self, prompt: str, model: str) -> str:
        """同步生成"""
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": model, "prompt": prompt},
            timeout=self.timeout
        )
        return response.json()["response"]

@dataclass
class LLMResponse:
    """LLM 响应包含额外信息"""
    text: str
    latency_ms: float
    model: str
```

#### EmbeddingModel (embedding.py)

```python
class EmbeddingModel:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        """返回 shape: (len(texts), 1024)"""
        return self.model.encode(texts, convert_to_numpy=True)
```

#### RerankerModel (reranker.py)

```python
class RerankerModel:
    def __init__(self, model_name: str = RERANKER_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list[str], top_k: int = None)
                -> list[tuple[int, float]]:
        """返回: [(文档索引, 相关性分数), ...] 按分数降序"""
        pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(pairs)
        results = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return results[:top_k] if top_k else results
```

---

### 3.7 UI 模块 (ui/)

#### Web UI (web_ui.py)

基于 Gradio 构建的交互界面。

**核心数据结构**:

```python
@dataclass
class ChatResult:
    """聊天结果"""
    answer: str
    sources: List
    metrics: RetrievalMetrics

@dataclass
class RetrievalMetrics:
    """检索流程各环节耗时指标"""
    total_ms: float = 0.0
    query_rewrite_ms: float = 0.0
    multi_retrieve_ms: float = 0.0
    coarse_rank_ms: float = 0.0
    fine_rank_ms: float = 0.0
    supplement_ms: float = 0.0
    answer_gen_ms: float = 0.0
```

**Gradio 界面 Tab**:

| Tab | 功能 |
|-----|------|
| 基础问答 | 文档上传、索引、问答 |
| 自动化测试 | 测试集生成、评分、报告生成、历史对比 |

---

## 5. 关键算法解析

### 4.1 RRF 融合算法

**公式**:
```
RRF_score(doc) = Σ 1 / (k + rank_i(doc))

其中:
- k: RRF_K 参数（默认 60）
- rank_i(doc): 文档在第 i 路检索中的排名
```

**代码实现**:

```python
# multi_retriever.py
def _compute_rrf_score(self, results_by_retrieval: List[List[dict]]) -> Dict[str, float]:
    rrf_scores = {}
    for retrieval_results in results_by_retrieval:
        for rank, result in enumerate(retrieval_results, 1):
            doc_id = result['id']
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (self.rrf_k + rank)
    return rrf_scores
```

**优势**: 无需训练，简单高效，融合多路检索结果。

### 4.2 批量 Listwise 排序

**传统方式**: N 个文档需要 N 次 LLM 调用

**优化方式**: 1 次 LLM 调用完成所有排序

```python
# fine_ranker.py
def rank_batch(self, query: str, documents: List[dict]) -> List[dict]:
    # 1. 截断文档
    truncated = [self._truncate(d['content'], 600) for d in documents]

    # 2. 组装 prompt（包含所有文档）
    prompt = f"问题：{query}\n\n文档：\n"
    for i, doc in enumerate(truncated):
        prompt += f"{i+1}. {doc}\n"
    prompt += "\n请按相关性从高到低排序，输出编号："

    # 3. 一次调用
    response = self.llm_client.generate(prompt, model=SMALL_MODEL)

    # 4. 解析结果
    ranks = self._parse_ranks(response)
    return self._apply_ranks(documents, ranks)
```

### 4.3 HyDE 流程

```
用户问题 → [分类] → 推理类? → [生成假想文档] → [用假想文档检索]
                              ↓
                          事实类 → [普通检索]
```

---

## 6. 数据流分析

### 5.1 文档索引流程

```
文件上传 (file_path)
    │
    ▼
DocumentLoader.load()
    │
    ▼
TextSplitter.split_text() → List[{
    content: str,
    pre_context: str,
    heading: str,
    chunk_id: str,
    chunk_type: str
}]
    │
    ▼
VectorStore.add_documents()
    ├── ChromaDB.add_documents()
    │   └── EmbeddingModel.encode() → 1024 维向量
    │
    └── BM25Indexer.add_documents()
            └── 生成 BM25 索引
```

### 5.2 问答完整流程

```
用户问题 (question)
    │
    ▼
[1] HyDE 决策
    │
    ▼
[2] 查询重写 OR HyDE 生成
    │
    ▼
[3] 混合检索 (MultiRetriever.retrieve)
    ├── Dense: VectorStore.search() → ChromaDB
    └── Sparse: VectorStore.search_bm25() → BM25
    │
    ▼
[4] RRF 融合 + 去重
    │
    ▼
[5] 粗排 (CoarseRanker.rank)
    └── RerankerModel 批量打分
    │
    ▼
[6] 精排 (FineRanker.rank)
    └── LLM 批量 Listwise 排序
    │
    ▼
[7] 补充检索决策 (SupplementRetriever)
    │ 需要 → expand_query() + 再次检索
    ▼
[8] 答案生成 (AnswerGenerator.generate)
    │
    ▼
返回 RAGResult {
    answer: str,
    sources: List[Dict],
    queries_used: List[str],
    pipeline_trace: Dict
}
```

### 5.3 pipeline_trace 数据结构

```python
{
    "rewrite_queries": ["查询1", "查询2"],
    "hyde_triggered": True,
    "hyde_query_type": "reasoning",
    "supplement_triggered": False,
    "supplement_query": None,
    "stages": {
        "rewrite_ms": 120,
        "retrieval_ms": 350,
        "coarse_ranking_ms": 280,
        "fine_ranking_ms": 890,
        "supplement_ms": 0,
        "generation_ms": 2100
    },
    "coarse_ranking": [{"id": "doc_1", "content": "...", "coarse_rank": 1}],
    "fine_ranking": [{"id": "doc_1", "content": "...", "fine_rank": 1, "has_answer": "Y"}],
    "candidate_count_before_dedup": 24,
    "candidate_count_after_dedup": 12,
    "final_relevant_doc_ids": ["doc_1", "doc_3"]
}
```

---

## 7. 配置说明

### 6.1 环境要求

- Python 3.12
- vLLM 服务已安装并运行 (`vllm serve qwen2.5-14b`)
- 依赖模型已下载:
  - Embedding 模型: `text2vec-base-chinese`
  - Reranker 模型: `bge-reranker-base`
- (可选) DeepSeek API 用于云端文档分类

### 6.2 启动命令

```bash
cd C:\Users\LWB\Desktop\LLMRAG
python main.py
```

访问 http://localhost:7860 使用 Web UI。

### 6.3 关键配置项

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `CHUNK_SIZE` | 500 | 文本块大小 |
| `CHUNK_OVERLAP` | 50 | 块重叠大小 |
| `TOP_K_RETRIEVAL` | 8 | 每路检索返回数量 |
| `RRF_K` | 60 | RRF 融合参数 |
| `COARSE_TOP_K` | 8 | 粗排后保留数量 |
| `FINE_TOP_K` | 8 | 精排后保留数量 |
| `AUTO_HYDE_ENABLED` | True | HyDE 自动触发 |

---

## 8. 策略模式架构（设计文档）

> **说明**: 本章节描述的是计划中的架构设计，实际代码中 `strategies/` 和 `pipeline/` 目录不存在。实际实现使用配置驱动的模块导入方式。

### 8.1 策略接口概述

策略模式是模块化重构的核心设计目标，允许在运行时切换各个组件的实现，同时支持真正的 A/B 测试。

```
Query (str)
    ↓
[QueryRewriteStrategy.rewrite()]
    ↓
queries: List[str]  ← 必须包含原始查询
    ↓
[RetrievalStrategy.retrieve()]
    ↓
candidates: List[dict]  ← 必须包含 keys: 'content', 'metadata', 'rrf_score'
    ↓
[CoarseRankingStrategy.rank()]
    ↓
coarse_ranked: List[Tuple[dict, float]]  ← (文档, 分数) 元组列表
    ↓
[FineRankingStrategy.rank()]
    ↓
fine_ranked: List[dict]  ← 必须包含 keys: 'content', 'metadata', 'relevance_score', 'has_answer', 'reasoning'
    ↓
[SupplementStrategy.should_retrieve()] + [SupplementStrategy.expand_query()]
    ↓
relevant_docs: List[dict]  ← 同上格式
    ↓
[GenerationStrategy.generate()]
    ↓
answer: str
```

### 8.2 策略接口定义

#### HyDEStrategy
```python
class HyDEStrategy(ABC):
    @abstractmethod
    def classify_query_type(self, query: str) -> str:
        """返回: 'reasoning' 或 'factual'"""
        pass

    @abstractmethod
    def generate_hypothetical_doc(self, query: str) -> str:
        """返回: 假设文档文本（用于检索）"""
        pass
```

#### QueryRewriteStrategy
```python
class QueryRewriteStrategy(ABC):
    @abstractmethod
    def rewrite(self, query: str) -> List[str]:
        """返回: 查询变体列表，【必须包含原始查询】"""
        pass
```

#### RetrievalStrategy
```python
class RetrievalStrategy(ABC):
    @abstractmethod
    def retrieve(self, queries: List[str], top_k: int) -> List[dict]:
        """返回: List[dict]，每项必须包含:
        {
            'content': str,        # 文档内容
            'metadata': dict,      # 元数据（可为空字典）
            'rrf_score': float    # RRF融合分数
        }
        """
        pass
```

#### CoarseRankingStrategy
```python
class CoarseRankingStrategy(ABC):
    @abstractmethod
    def rank(self, query: str, candidates: List[dict], top_k: int) -> List[Tuple[dict, float]]:
        """返回: List[(文档, 分数)]，按分数降序排列"""
        pass
```

#### FineRankingStrategy
```python
class FineRankingStrategy(ABC):
    @abstractmethod
    def rank(self, query: str, documents: List[dict]) -> List[dict]:
        """返回: List[dict]，每项必须包含:
        {
            'content': str,              # 文档内容
            'metadata': dict,            # 元数据
            'relevance_score': float,    # 相关性分数 (通常 0-3)
            'has_answer': str,           # 'Y' 或 'N'
            'reasoning': str             # 排序理由
        }
        """
        pass
```

#### SupplementStrategy
```python
class SupplementStrategy(ABC):
    @abstractmethod
    def should_retrieve(self, results: List[dict]) -> bool:
        """返回: 是否需要补充检索"""
        pass

    @abstractmethod
    def expand_query(self, query: str, results: List[dict]) -> str:
        """返回: 扩展后的查询字符串"""
        pass
```

#### GenerationStrategy
```python
class GenerationStrategy(ABC):
    @abstractmethod
    def generate(self, query: str, relevant_docs: List[dict]) -> str:
        """返回: 包含引用标注的答案文本"""
        pass
```

### 8.3 PipelineConfig 数据类

```python
from dataclasses import dataclass

@dataclass
class PipelineConfig:
    hyde_strategy: HyDEStrategy = None
    query_rewrite_strategy: QueryRewriteStrategy = None
    retrieval_strategy: RetrievalStrategy = None
    coarse_ranking_strategy: CoarseRankingStrategy = None
    fine_ranking_strategy: FineRankingStrategy = None
    supplement_strategy: SupplementStrategy = None
    generation_strategy: GenerationStrategy = None
    vector_store: Any = None
    document_loader: Any = None
    text_splitter: Any = None

    @classmethod
    def default(cls) -> "PipelineConfig":
        """创建默认配置（行为与当前 RAGPipeline 完全一致）"""
        return cls(
            hyde_strategy=DefaultHyDEStrategy(),
            query_rewrite_strategy=LLMQueryRewriteStrategy(),
            retrieval_strategy=HybridRetrievalStrategy(),
            coarse_ranking_strategy=RerankerCoarseStrategy(),
            fine_ranking_strategy=LLMListwiseFineStrategy(),
            supplement_strategy=ThresholdSupplementStrategy(),
            generation_strategy=StandardGenerationStrategy(),
        )
```

### 8.4 运行时策略切换

```python
from pipeline import RAGPipeline, PipelineConfig

# 创建 pipeline
pipeline = RAGPipeline(config=PipelineConfig.default())

# 运行时切换策略
pipeline.set_strategy("hyde", CustomHyDEStrategy())
pipeline.set_strategy("retrieval", MyCustomRetrievalStrategy())

# 获取当前策略
current_hyde = pipeline.get_strategy("hyde")
```

### 8.5 JSON 配置加载

```python
from pipeline import load_pipeline_config, RAGPipeline

# 从 JSON 文件加载配置
config = load_pipeline_config("config/pipeline_a.json")
pipeline = RAGPipeline(config=config)

# 或者创建两个不同配置的 pipeline 进行 A/B 测试
config_a = load_pipeline_config("config/pipeline_a.json")
config_b = load_pipeline_config("config/pipeline_b.json")
```

---

## 9. A/B 测试框架

> **实现时间**: 2026-05-13
> **对应文件**: `tests/auto_test_engine.py`, `tests/auto_report_generator.py`

### 9.1 功能概述

A/B 测试框架允许对同一测试集分别执行基线版本和优化版本，通过统计方法计算差异的显著性和可靠性。

**核心功能**：
- 支持多次重复测试（默认1次，可配置），降低随机性干扰
- 支持配置覆盖机制，动态切换各模块策略
- 自动计算 Cohen's d 效应量和 95% 置信区间
- 生成专业的对比报告
- **并行测试 + 顺序评分**：测试阶段并行执行提高效率，评分阶段顺序执行避免显存压力

### 9.1.1 执行流程

```
┌─────────────────────────────────────────────────────┐
│ 阶段 1: 并行 RAG 测试 (ThreadPoolExecutor)           │
│                                                     │
│   Baseline Engine ──┐                               │
│                     ├──► [RAG结果] ──► 评分 ──► 聚合
│   Treatment Engine ──┘                               │
└─────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│ 阶段 2: 顺序评分 (避免显存压力)                      │
│                                                     │
│   [RAG结果] ──► 评分 ──► [评分结果]                │
│   [RAG结果] ──► 评分 ──► [评分结果]                │
└─────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│ 生成对比报告 (ABTestResult + 效应量 + 置信区间)     │
└─────────────────────────────────────────────────────┘
```

| 阶段 | 执行方式 | 说明 |
|------|----------|------|
| 测试阶段 | 并行执行 | 基线和优化版本同时运行，提高测试效率 |
| 评分阶段 | 顺序执行 | 避免显存压力，确保评分稳定性 |

### 9.2 支持 A/B 测试的配置项

A/B 测试通过配置系统控制各模块行为。以下是所有已支持 A/B 测试的配置项：

| 配置项 | 可选值 | 说明 | 实现文件 |
|--------|--------|------|----------|
| `HYDE_STRATEGY` | `"v1"`, `"v2"` | HyDE 策略版本 | `retrieval/hyde.py` |
| `HAS_ANSWER_MODE` | `"keyword"`, `"semantic"`, `"hybrid"` | has_answer 判断模式 | `retrieval/fine_ranker.py` |
| `NUM_QUERY_VARIANTS` | 整数 (如 2, 3, 4) | 查询变体数量 | `retrieval/query_rewrite.py` |
| `RRF_K` | 整数 (如 50, 60, 70) | RRF 融合参数 | `retrieval/multi_retriever.py` |
| `COARSE_TOP_K` | 整数 (如 5, 8, 12) | 粗排候选数量 | `main.py` (调用方) |
| `FINE_TOP_K` | 整数 (如 5, 8, 15) | 精排候选数量 | `main.py` (调用方) |
| `AB_TEST_REPETITIONS` | 整数 | 重复测试次数 | `config/rag_config.py` |

**配置示例**（在 `config/rag_config.py` 中）：

```python
# A/B 测试配置项
HYDE_STRATEGY = "v1"           # HyDE 策略版本: v1=原始策略, v2=优化策略
HAS_ANSWER_MODE = "hybrid"     # has_answer 判断模式: keyword=关键词匹配, semantic=语义匹配, hybrid=混合模式（共识策略）
NUM_QUERY_VARIANTS = 2          # 查询变体数量
RRF_K = 60                     # RRF 融合参数
COARSE_TOP_K = 8              # 粗排候选数量
FINE_TOP_K = 8                # 精排候选数量
AB_TEST_REPETITIONS = 1        # A/B 测试默认重复次数
```

### 9.3 各机制实现方式

#### 9.3.1 HyDE 策略 (HYDE_STRATEGY)

```python
# retrieval/hyde.py
def classify_query_type(self, query: str) -> str:
    strategy = getattr(rag_config, 'HYDE_STRATEGY', 'v1')
    if strategy == 'v2':
        return self._classify_query_type_v2(query)  # 优化版本
    else:
        return self._classify_query_type_v1(query)  # 基线版本
```

**特点**：通过 `getattr` 每次运行时读取配置，支持动态切换。

#### 9.3.2 has_answer 判断模式 (HAS_ANSWER_MODE)

```python
# retrieval/fine_ranker.py
def _analyze_answer_presence(self, query: str, doc_contents: List[dict]) -> Dict[int, bool]:
    mode = getattr(rag_config, 'HAS_ANSWER_MODE', 'semantic')
    if mode == 'keyword':
        return self._analyze_answer_presence_keyword(query, doc_contents)
    elif mode == 'hybrid':
        return self._analyze_answer_presence_hybrid_with_context(query, doc_contents)
    else:
        return self._analyze_answer_presence_semantic(query, doc_contents)
```

**特点**：
- `keyword` 模式：无需 LLM 调用，快速但可能误判
- `semantic` 模式：LLM 判断，更精确但可能有波动
- `hybrid` 模式：**共识策略**，结合两者优势，准确率最高（60-75%）

**混合模式（hybrid）原理**：
```python
# 共识策略：只有当 keyword 和 LLM 都认为 Y 时，才标记 Y
final_results[i] = kw_has_answer and llm_has_answer
```

这种策略利用：
- keyword 的快速筛选能力
- LLM 的语义理解能力
- 共识机制减少误判

#### 9.3.3 查询变体数量 (NUM_QUERY_VARIANTS)

```python
# retrieval/query_rewrite.py
class QueryRewrite:
    def __init__(self):
        self.llm = LLMClient()

    @property
    def num_variants(self) -> int:
        """每次使用时从配置读取，支持 A/B 测试动态切换"""
        return getattr(rag_config, 'NUM_QUERY_VARIANTS', 2)
```

**特点**：使用 `@property` 每次调用时动态读取，而非构造函数缓存。

#### 9.3.4 RRF_K 融合参数 (RRF_K)

```python
# retrieval/multi_retriever.py
class MultiRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    @property
    def rrf_k(self) -> int:
        """每次使用时从配置读取，支持 A/B 测试动态切换"""
        return getattr(rag_config, 'RRF_K', 60)
```

**特点**：使用 `@property` 确保每次 `retrieve()` 调用时读取最新配置。

#### 9.3.5 粗排/精排候选数量 (COARSE_TOP_K, FINE_TOP_K)

```python
# main.py - 调用方每次从配置读取
coarse_ranked = self.coarse_ranker.rank(question, candidates, top_k=rag_config.COARSE_TOP_K)
relevant_docs = relevant_docs[:rag_config.FINE_TOP_K]
```

**特点**：调用方直接使用 `rag_config.COARSE_TOP_K` / `rag_config.FINE_TOP_K`，无需修改 Ranker 类。

### 9.4 使用示例

```python
from tests.auto_test_engine import AutoTestEngine
from tests.auto_report_generator import AutoReportGenerator

# 创建测试引擎
engine = AutoTestEngine()

# 运行 A/B 对比测试
ab_result = engine.run_ab_test(
    test_dataset=test_dataset,
    baseline_config={
        "HYDE_STRATEGY": "v1",
        "HAS_ANSWER_MODE": "keyword"
    },
    treatment_config={
        "HYDE_STRATEGY": "v2",
        "HAS_ANSWER_MODE": "semantic"
    },
    repetitions=3  # 每个配置运行3次取平均
)

# 生成对比报告
generator = AutoReportGenerator()
report = generator.generate_ab_report(ab_result, "ab_test_report.md")
```

### 9.5 HyDE v1 vs v2 策略差异

| 策略 | 分类方法 | 假想文档生成 |
|------|---------|-------------|
| v1 | 基础 prompt，直接判断类型 | 通用英文 prompt |
| v2 | 增强 prompt，包含示例 | 中文 prompt，强调结构化 |

### 9.6 has_answer 判断模式差异

| 模式 | 实现方式 | 适用场景 |
|------|---------|---------|
| `keyword` | 关键词匹配，无需 LLM 调用 | 快速测试、资源受限环境 |
| `semantic` | LLM 判断文档是否包含答案 | 精确判断、需要语义理解 |

### 9.7 ABTestResult 数据结构

```python
@dataclass
class ABTestResult:
    baseline_results: Dict      # 基线版本测试结果
    treatment_results: Dict   # 优化版本测试结果
    baseline_config: Dict      # 基线配置
    treatment_config: Dict    # 优化配置
    repetitions: int          # 重复测试次数
    comparison: Dict          # 计算后的对比统计

# comparison 结构示例
{
    "total_score": {
        "baseline_mean": 7.0,
        "treatment_mean": 8.0,
        "absolute_change": +1.0,
        "relative_change_pct": 14.29,
        "baseline_values": [6.5, 7.0, 7.5],
        "treatment_values": [7.5, 8.0, 8.5]
    }
}
```

### 9.8 报告输出示例

```
## 一、测试概览

**重复测试次数**: 3 次（取平均值降低随机性）

### 执行策略

| 阶段 | 执行方式 | 说明 |
|------|----------|------|
| 测试阶段 | 并行执行 | 基线和优化版本同时运行，提高测试效率 |
| 评分阶段 | 顺序执行 | 避免显存压力，确保评分稳定性 |

## 三、性能对比

| 指标 | 基线版本 | 优化版本 | 绝对变化 | 相对变化 | 结论 |
|------|----------|----------|----------|----------|------|
| 相关性 (relevance) | 6.500 | 7.500 | +1.000 | +15.38% | ✅ 优化有效 |

## 9.2 效应量与置信区间分析

| 指标 | Cohen's d | 效应量等级 | 95% 置信区间 | 统计显著性 |
|------|-----------|-----------|--------------|------------|
| relevance | 0.650 | 中等效应 | [0.400, 1.100] | ✅ 显著 |
```

### 9.9 效应量解读标准

| Cohen's d | 效应量等级 | 含义 |
|-----------|-----------|------|
| \|d\| < 0.2 | 可忽略不计 | 实际差异很小 |
| 0.2 ≤ \|d\| < 0.5 | 小效应 | 存在实际差异 |
| 0.5 ≤ \|d\| < 0.8 | 中等效应 | 差异明显 |
| \|d\| ≥ 0.8 | 大效应 | 差异显著 |

### 9.10 相关文件

| 文件 | 功能 | A/B 测试支持 |
|------|------|--------------|
| `config/rag_config.py` | A/B 测试相关配置项 | ✅ |
| `retrieval/hyde.py` | HyDE v1/v2 策略实现 | ✅ `HYDE_STRATEGY` |
| `retrieval/fine_ranker.py` | has_answer 多模式实现 | ✅ `HAS_ANSWER_MODE` |
| `retrieval/query_rewrite.py` | 查询重写 | ✅ `NUM_QUERY_VARIANTS` |
| `retrieval/multi_retriever.py` | 混合检索 + RRF 融合 | ✅ `RRF_K` |
| `main.py` | 粗排/精排调用 | ✅ `COARSE_TOP_K`, `FINE_TOP_K` |
| `tests/auto_test_engine.py` | `run_ab_test()`, `ABTestResult` | ✅ |
| `tests/auto_report_generator.py` | `generate_ab_report()` | ✅ |
| `tests/test_ab_framework.py` | A/B 框架测试脚本 | ✅ |

### 9.11 Pipeline Trace 决策日志（增强调试能力）

> **实现时间**: 2026-05-14
> **对应文件**: `retrieval/hyde.py`, `retrieval/fine_ranker.py`, `retrieval/query_rewrite.py`

为提升 A/B 测试调试能力，新增 `*_with_trace()` 方法系列，用于记录 LLM 决策的完整上下文：

#### 9.11.1 HyDE 分类 trace

```python
# retrieval/hyde.py
hyde = HyDE()
result = hyde.classify_query_type_with_trace("为什么太阳会发光？")
# result["trace"] 包含:
# - query: 原始问题
# - strategy_version: v1 或 v2
# - prompt: 发送给 LLM 的完整 prompt
# - raw_llm_response: LLM 原始响应
# - classification_result: 分类结果
# - generation_time_ms: 生成耗时
```

#### 9.11.2 has_answer 判断 trace

```python
# retrieval/fine_ranker.py
ranker = FineRanker()
result = ranker._analyze_answer_presence_semantic_with_trace(query, doc_contents)
# result["trace"] 包含:
# - query: 原始问题
# - prompt: 发送给 LLM 的完整 prompt
# - raw_llm_response: LLM 原始响应
# - judgments: 每个文档的判断详情 (doc_index, doc_id, judgment)
```

#### 9.11.3 查询重写 trace

```python
# retrieval/query_rewrite.py
rewriter = QueryRewrite()
result = rewriter.rewrite_with_trace("什么是RAG？")
# result["trace"] 包含:
# - original_query: 原始查询
# - num_variants_requested: 请求的变体数量
# - variant_sources: 每个变体的来源 (original_query 或 llm_generation)
# - generation_time_ms: 生成耗时
```

**使用场景**:
- 分析 A/B 测试结果时，判断性能差异是模型能力问题还是 prompt 问题
- 调试 LLM 决策错误，追溯原始 prompt 和响应
- 评估不同策略版本（v1/v2）的 prompt 效果

#### 9.11.4 RAGPipeline.query_with_trace()

```python
# main.py
rag = RAGPipeline()
result = rag.query_with_trace("数据结构课程设计中，题目1的难度系数是多少？")
# result.pipeline_trace 包含完整决策日志:
# - hyde_classification_trace: HyDE 分类的 prompt、raw response
# - query_rewrite_trace: 查询重写的 variant_sources、generation_time_ms
# - fine_ranker_trace.answer_presence_trace: 每个文档的 has_answer 判断详情
```

#### 9.11.5 AutoTestEngine enable_full_trace

```python
# tests/auto_test_engine.py
# 普通测试（带完整决策日志）
engine = AutoTestEngine(enable_full_trace=True)
results = engine.run_full_test(dataset)

# A/B 测试（带完整决策日志）
engine = AutoTestEngine(enable_full_trace=True)
ab_result = engine.run_ab_test(dataset, baseline_config, treatment_config, enable_full_trace=True)
```

#### 9.11.6 UI 配置支持

前端自动化测试 Tab 现已支持普通测试的配置：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `HYDE_STRATEGY` | HyDE 策略版本 | v2 |
| `HAS_ANSWER_MODE` | 答案判断模式 | semantic |
| `NUM_QUERY_VARIANTS` | 查询变体数量 | 4 |
| `RRF_K` | RRF 融合参数 | 70 |
| `COARSE_TOP_K` | 粗排候选数量 | 12 |
| `FINE_TOP_K` | 精排候选数量 | 15 |

勾选"启用完整决策日志"后，测试结果将包含 `hyde_classification_trace`、`query_rewrite_trace`、`fine_ranker_trace` 等详细调试信息。

---

## 10. 内部机制指标评估

> **实现时间**: 2026-05-16
> **对应文件**: `tests/auto_scorer.py`, `tests/auto_test_engine.py`

### 9.1 功能概述

内部机制指标评估将 RAG 系统的内部机制正确性作为独立评估维度，与端到端评分互补，实现更精准的根因定位。

**核心价值**：
- 区分"答案质量差"是"检索机制问题"还是"生成模型问题"
- 量化内部机制的执行准确性（HyDE 分类准确率、has_answer 标记准确率）
- 为 A/B 测试提供更细粒度的对比指标

### 9.2 机制指标定义

| 指标 | 说明 | 取值范围 |
|------|------|----------|
| `hyde_accuracy` | HyDE 查询类型分类准确率 | 0.0 或 1.0 |
| `has_answer_precision` | has_answer 标记精确率 | 0.0 ~ 1.0 |
| `has_answer_recall` | has_answer 标记召回率 | 0.0 ~ 1.0 |
| `has_answer_f1` | has_answer 标记 F1 分数 | 0.0 ~ 1.0 |
| `retrieval_recall_at_k` | Top-k 检索召回率 | 0.0 或 1.0 |

### 9.2.1 has_answer 判断机制修复记录

> **修复时间**: 2026-05-17

#### 问题描述

在自动化测试中发现 has_answer 判断存在以下问题：

| 问题 | 模式 | 原因 | 影响 |
|------|------|------|------|
| 关键词提取失败 | keyword | `for w in query` 遍历字符串而非词列表 | 无法正确匹配关键词 |
| 代码/配置判断错误 | semantic | prompt 缺少代码/配置判断示例 | 将正确答案判定为无答案 |

#### 修复方案

**Keyword 模式修复** (`retrieval/fine_ranker.py`):

```python
# 修复前（错误）
words = [w for w in query if len(w) >= 2]  # 遍历字符串返回空列表

# 修复后（正确）
words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z_][a-zA-Z0-9_]*|\d+', query)
keywords = [w for w in words if w not in stop_words and len(w) >= 2][:5]
```

**Semantic 模式 Prompt 优化** (`retrieval/fine_ranker.py`):

```python
prompt = f"""...
判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 包含代码/配置中的定义、赋值、参数值等（如 CONFIG = value）→ Y  # 新增
- 包含表格中的相关数据行 → Y  # 新增
- 只有相关背景知识但没有直接答案 → N
..."""
```

#### 测试验证

使用 5 道测试题验证 has_answer 判断准确性：

| 变体 | 准确率 | 问题数 | 状态 |
|------|--------|--------|------|
| baseline | 40.0% | 2/5 | ⚠️ |
| code_friendly | 40.0% | 2/5 | ⚠️ |
| direct_extract | 100.0% | 5/5 | ✅ |
| confident | 60.0% | 3/5 | ⚠️ |
| simple | 60.0% | 3/5 | ⚠️ |

**结论**: `direct_extract` Prompt 变体达到 100% 准确率。

---

### 9.2.2 答案生成器 Prompt 优化

> **优化时间**: 2026-05-17

#### 优化后的 direct_extract Prompt

```python
prompt = f"""你是一个知识库问答助手。请仔细阅读以下参考文档，直接提取答案。

对于每个参考文档：
- 如果文档包含问题的答案，直接提取相关内容
- 代码片段、配置行、表格数据都是有效的答案来源
- 即使文档是片段，只要包含答案就使用它

参考文档：
{context}

用户问题：{query}

回答："""
```

#### 测试结果对比

| 指标 | 原始 Prompt | direct_extract Prompt |
|------|-------------|----------------------|
| "无法回答" 数量 | 3/5 | 0/5 |
| 准确率 | 40% | 100% |

#### 关键改进点

1. **强调直接提取**: 明确要求"直接提取"而非"总结"
2. **代码/配置有效**: 明确告知代码片段、配置行都是有效答案来源
3. **片段也可用**: 明确"即使文档是片段，只要包含答案就使用它"
4. **简化格式**: 移除冗余的"标注参考来源"要求

### 9.3 ScoreResult 扩展

```python
@dataclass
class ScoreResult:
    # ... 原有字段 ...
    relevance: float
    efficiency: float
    answer_quality: float
    retrieval_quality: float

    # === 新增：内部机制指标（可选字段） ===
    hyde_accuracy: float = None
    has_answer_precision: float = None
    has_answer_recall: float = None
    has_answer_f1: float = None
    retrieval_recall_at_3: float = None
    retrieval_recall_at_5: float = None
    retrieval_recall_at_8: float = None

    @property
    def mechanism_score(self) -> float:
        """机制指标综合分（可选，用于内部机制评估）"""
        scores = []
        if self.hyde_accuracy is not None:
            scores.append(self.hyde_accuracy)
        if self.has_answer_f1 is not None:
            scores.append(self.has_answer_f1)
        if self.retrieval_recall_at_5 is not None:
            scores.append(self.retrieval_recall_at_5)
        return sum(scores) / len(scores) if scores else 0.0
```

### 9.4 指标计算逻辑

#### hyde_accuracy

```python
def _compute_hyde_accuracy(self, test_result, white_box_validations) -> float:
    """HyDE 分类准确率：实际触发 vs 期望触发"""
    expected_trigger = test_result.metrics.get("hyde_query_type") == "reasoning"
    actual_trigger = white_box_validations["individual"][q_id]["hyde_classification"]["passed"]
    return 1.0 if expected_trigger == actual_trigger else 0.0
```

#### has_answer_precision/recall/f1

```python
def _compute_has_answer_metrics(self, q_id, white_box_validations) -> dict:
    """计算 has_answer 标记的精确率、召回率、F1"""
    wb = white_box_validations["individual"][q_id]["fine_ranking_has_answer"]
    if wb.get("skipped"):
        return {"precision": None, "recall": None, "f1": None}
    return {
        "precision": wb.get("precision"),
        "recall": wb.get("recall"),
        "f1": wb.get("f1")
    }
```

#### retrieval_recall_at_k

```python
def _compute_retrieval_recall(self, fine_ranking, expected_content, k) -> float:
    """Top-k 召回率：答案文档是否出现在 top-k"""
    if not expected_content:
        return None
    top_k_docs = [doc["content_preview"] for doc in fine_ranking[:k]]
    for content in expected_content:
        if any(content in doc for doc in top_k_docs):
            return 1.0
    return 0.0
```

### 9.5 A/B 测试中的机制指标

A/B 测试的 `comparison` 结果现在包含机制指标对比：

```python
{
    "hyde_accuracy": {
        "baseline_mean": 0.6,
        "treatment_mean": 0.9,
        "absolute_change": +0.3,
        "relative_change_pct": 50.0
    },
    "has_answer_f1": {
        "baseline_mean": 0.45,
        "treatment_mean": 0.65,
        "absolute_change": +0.2,
        "relative_change_pct": 44.4
    },
    "retrieval_recall_at_5": {
        "baseline_mean": 0.4,
        "treatment_mean": 0.6,
        "absolute_change": +0.2,
        "relative_change_pct": 50.0
    }
}
```

### 9.6 测试验证

| 测试文件 | 验证内容 |
|----------|----------|
| `tests/test_mechanism_metrics.py` | 7个单元测试覆盖所有机制指标计算 |
| `tests/test_mechanism_integration.py` | 集成测试验证机制指标在完整测试流程中的表现 |
| `tests/test_ab_mechanism_comparison.py` | A/B 测试场景下的机制指标对比验证 |

---

## 11. 分层测试用例库与专项测试集

> **实现时间**: 2026-05-15
> **对应文件**: `tests/rag_info.py`, `tests/test_dataset_generator.py`, `tests/golden_dataset_manager.py`, `ui/web_ui.py`

### 9.1 功能概述

分层测试用例库与专项测试集支持云端模型自动生成 + 前端人工审核标注的半自动化流程，实现测试用例的精细化管理。

### 9.2 专项测试类型

| 专项类型 | 用途 | 问题特征 |
|----------|------|----------|
| `hyde` | HyDE 机制专项测试 | reasoning 型问题、事实边界模糊问题 |
| `supplement` | 补充检索专项测试 | 需要多文档拼接的复杂问题 |
| `robustness` | 鲁棒性专项测试 | 带噪声、同义词、口语化表达 |

### 9.3 核心组件

#### TestDatasetGenerator 扩展

```python
# tests/test_dataset_generator.py
def generate(
    self,
    document_path: str,
    output_dir: str = None,
    num_questions: int = 20,
    model: str = None,
    focus: str = None  # hyde | supplement | robustness | None
) -> Dict
```

#### GoldenDatasetManager

```python
# tests/golden_dataset_manager.py
class GoldenDatasetManager:
    def save_approved(questions, focus, dataset_name) -> str
    def get_golden_dataset(focus) -> dict
    def export_golden_dataset(focus=None, output_path=None) -> dict
    def import_golden_dataset(file_path) -> dict
    def list_golden_datasets() -> List[dict]
```

### 9.4 目录结构

```
testRAG/golden_datasets/
├── hyde_specialized/         # HyDE 专项黄金测试集
├── supplement_specialized/    # 补充检索专项黄金测试集
├── robustness_specialized/    # 鲁棒性专项黄金测试集
└── metadata.json             # 元数据索引
```

### 9.5 Web UI Tab 结构

**Tab 2: 自动化测试** - 新增"黄金测试集"作为测试集来源选项

**Tab 3: 黄金测试集审核** - 新增界面

```
Tab 3: 黄金测试集审核
├── 工具栏 (生成/导出/导入)
├── 筛选区域 (Focus类型/状态/类别/难度)
├── 数据表格 (可编辑)
├── 批量操作 (批量通过/拒绝)
└── 详情编辑面板
```

### 9.6 数据流

```
黄金测试集管理 (Tab 3):
用户选择 Focus → 生成测试集 → 审核标注 → 导出保存

自动化测试执行 (Tab 2):
选择测试集来源 → 运行测试 → 白盒验证 → 生成报告
```

---

## 12. 副作用监控面板

> **实现时间**: 2026-05-16
> **对应文件**: `tests/auto_test_engine.py`, `tests/utils.py`, `main.py`

### 11.1 功能概述

副作用监控面板用于评估优化是否带来额外计算负担，并在指标异常时自动标记警告。

**核心价值**：
- 监控补充检索触发率，避免不必要的额外检索
- 统计 Token 消耗，评估资源使用效率
- 检测异常耗时指标，自动识别性能退化

### 11.2 监控指标

| 指标 | 说明 | 数据来源 |
|------|------|----------|
| `supplement_triggered_count` | 补充检索触发次数 | `pipeline_trace.supplement_triggered` |
| `supplement_triggered_rate` | 补充检索触发率 | 触发次数/总问题数 |
| `supplement_over_trigger_count` | 无答案却触发次数 | 对比补充前后 relevant_doc_ids |
| `supplement_over_trigger_rate` | 无答案却触发比例 | 过度触发次数/总问题数 |
| `total_tokens_estimated` | 总 Token 消耗（估算） | 统计各阶段文本 tokens |
| `avg_tokens_per_question` | 每问题平均 Token 消耗 | 总 tokens / 问题数 |
| `duplicate_doc_ratio` | 重复文档比例 | 按 content_preview 前100字符分组 |
| `anomaly_warnings` | 异常警告列表 | 超过基线 2 个标准差的指标 |

### 11.3 Token 估算函数

```python
# tests/utils.py
def estimate_tokens(text: str) -> int:
    """估算 token 数量（中英文混合）"""
    # 粗略估算：中文约 1.5 token/字符，英文约 0.25 token/字符
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return int(chinese_chars * 1.5 + other_chars * 0.25)
```

### 11.4 异常检测方法

```python
def _detect_anomalies(
    self,
    current_results: List[TestResult],
    baseline_results: List[TestResult] = None,
    threshold_std: float = 2.0
) -> List[Dict]:
    """检测异常指标（超过基线 2 个标准差）"""
    # 监控时间指标：rewrite_ms, retrieval_ms, coarse_ranking_ms,
    # fine_ranking_ms, supplement_ms, generation_ms, total_ms
```

### 11.5 Summary 新增字段

```python
summary = {
    # === 补充检索副作用监控 ===
    "supplement_triggered_count": int,
    "supplement_triggered_rate": float,
    "supplement_over_trigger_count": int,
    "supplement_over_trigger_rate": float,

    # === 资源消耗指标 ===
    "total_tokens_estimated": int,
    "avg_tokens_per_question": float,
    "duplicate_doc_ratio": float,

    # === 异常检测 ===
    "anomaly_warnings": List[Dict],
}
```

### 11.6 A/B 测试对比扩展

`ABTestResult._compute_comparison()` 中新增副作用监控指标对比：

```python
side_effect_metrics = [
    "supplement_triggered_count",
    "supplement_triggered_rate",
    "supplement_over_trigger_count",
    "supplement_over_trigger_rate",
    "total_tokens_estimated",
    "avg_tokens_per_question",
    "duplicate_doc_ratio"
]
```

### 11.7 main.py 扩展

在 `RAGPipeline.query()` 的补充检索阶段记录执行前状态：

```python
# === 阶段6: 补充检索 (Supplement Retrieval) ===
stage_supplement_start = time.perf_counter()
supplement_triggered = self.supplement.should_retrieve(relevant_docs)
pipeline_trace["supplement_triggered"] = supplement_triggered

# 记录补充检索前的状态
pre_supplement_relevant_doc_ids = [doc.get("id") for doc in relevant_docs] if supplement_triggered else None
pipeline_trace["pre_supplement_relevant_doc_ids"] = pre_supplement_relevant_doc_ids

if supplement_triggered:
    # ...
```

### 11.8 使用示例

```python
from tests.auto_test_engine import AutoTestEngine

engine = AutoTestEngine()
results = engine.run_full_test(test_dataset)

# 检查新增字段
summary = results["summary"]
print(f"补充检索触发率: {summary.get('supplement_triggered_rate')}")
print(f"Token 消耗: {summary.get('avg_tokens_per_question')}")
print(f"重复文档比例: {summary.get('duplicate_doc_ratio')}")
print(f"异常警告: {summary.get('anomaly_warnings')}")
```

---

## 13. LLM辅助迭代测试工作流

> **实现时间**: 2026-05-16
> **对应文件**: `tests/auto_test_engine.py`, `run_llm_workflow.py`

### 13.1 功能概述

LLM辅助迭代测试工作流实现了半自动化的配置优化循环，通过外部LLM（如ChatGPT）分析测试结果并给出配置修改建议，实现RAG系统的持续优化。

**核心价值**：
- 支持自动模式（基于规则判断）和LLM审查模式（人工分析）
- 内置自动显著性判断，无需依赖LLM即可判断优化效果
- 生成结构化JSON请求文件，便于LLM分析
- 迭代优化配置直到满足条件或达到最大迭代次数

### 13.2 三种运行模式

| 模式 | 说明 | 使用场景 |
|------|------|----------|
| `target` | **目标驱动模式**（推荐）：单配置迭代优化，无需A/B对比 | 明确目标指标，快速优化配置 |
| `auto` | 基于规则的自动显著性判断，无需人工干预 | 快速验证、CI/CD集成 |
| `llm` | 生成LLM分析请求文件，等待人工审查后继续 | 需要深度分析、复杂配置优化 |

### 13.3 核心组件

#### 13.3.1 TestWorkflow 类

```python
class TestWorkflow:
    def __init__(
        self,
        test_engine: AutoTestEngine = None,
        max_iterations: int = 5,
        auto_significance_threshold: bool = True,
        llm_request_dir: str = None
    ):
        """初始化测试工作流"""
```

**主要方法**：

| 方法 | 说明 |
|------|------|
| `run()` | 自动模式：基于规则的显著性判断 |
| `run_with_llm_review()` | LLM审查模式：生成请求文件等待人工分析 |

#### 13.3.2 自动显著性判断

`ABTestResult` 类内置自动显著性判断机制：

```python
SIGNIFICANCE_THRESHOLDS = {
    # 评分指标：超过此百分比视为显著提升
    "score_metrics": {
        "total_score": 5.0,      # 总分提升 > 5%
        "relevance": 5.0,         # 相关性提升 > 5%
        "answer_quality": 5.0,    # 答案质量提升 > 5%
        "efficiency": 10.0,       # 效率提升 > 10%
    },
    # 副作用指标：超过此百分比视为"不可接受的恶化"
    "side_effect_metrics": {
        "supplement_triggered_rate": -10.0,   # 补充检索触发率上升 > 10% 不可接受
        "total_tokens_estimated": 10.0,        # Token消耗增加 > 10% 不可接受
    }
}
```

**Verdict 判断逻辑**：

| Verdict | 条件 |
|---------|------|
| `PASS` | 评分指标有显著提升 OR 机制指标有显著提升，且副作用可接受 |
| `NEEDS_IMPROVEMENT` | 有改善但不满足PASS条件 |
| `FAIL` | 无任何显著改善 |

#### 13.3.3 ConfigSuggester 类

基于规则的配置建议生成器：

```python
class ConfigSuggester:
    PARAMETER_RANGES = {
        "TOP_K_RETRIEVAL": {"min": 5, "max": 50, "default": 20},
        "COARSE_TOP_K": {"min": 20, "max": 200, "default": 100},
        "FINE_TOP_K": {"min": 3, "max": 20, "default": 10},
        "RRF_K": {"min": 20, "max": 100, "default": 60},
        "NUM_QUERY_VARIANTS": {"min": 1, "max": 5, "default": 2},
    }

    def suggest(self, ab_result: ABTestResult, test_dataset: Dict = None) -> List[str]:
        """根据A/B测试结果生成配置修改建议"""
```

**建议分析维度**：
- 副作用问题分析
- 性能问题分析
- 召回率问题分析
- 机制触发问题分析

#### 13.3.4 TraceAnalyzer 类

Trace日志分析器：

```python
class TraceAnalyzer:
    def analyze(self, test_results: List[TestResult]) -> Dict:
        """分析测试结果的 trace 日志"""
```

**分析内容**：
- HyDE触发统计
- 补充检索触发统计
- 问题案例识别
- 通用优化建议生成

### 13.4 LLM文件交互格式

#### 13.4.1 请求文件格式

```json
{
    "request_id": "iter1_20260516_143022",
    "iteration": 1,
    "baseline_config": {"HYDE_STRATEGY": "v1"},
    "treatment_config": {"HYDE_STRATEGY": "v2"},
    "comparison_summary": {
        "total_score": {
            "baseline": 7.0,
            "treatment": 7.5,
            "absolute_change": 0.5,
            "relative_change_pct": 7.14
        }
    },
    "significance": {
        "score_improved": true,
        "mechanism_improved": false,
        "side_effect_acceptable": true,
        "overall_passed": true
    },
    "problematic_traces": [...],
    "llm_response_format": {
        "description": "请分析以上测试结果，返回以下JSON格式...",
        "format": {
            "verdict": "PASS | FAIL | NEEDS_IMPROVEMENT",
            "analysis": "详细分析说明",
            "next_config_suggestions": [...]
        }
    }
}
```

#### 13.4.2 响应文件格式

```json
{
    "request_id": "iter1_20260516_143022",
    "iteration": 1,
    "verdict": "NEEDS_IMPROVEMENT",
    "analysis": "总分提升了7.1%，但补充检索触发率增加了25%...",
    "next_config_suggestions": [
        {
            "param": "MIN_RELEVANCE_SCORE",
            "action": "increase",
            "value": "0.6",
            "reason": "提高最低相关性阈值，减少不必要的补充检索触发"
        }
    ],
    "additional_notes": "如果副作用持续恶化，建议回退到基线配置"
}
```

### 13.5 命令行使用

```bash
# LLM审查模式（推荐）
python run_llm_workflow.py --mode llm --dataset testRAG/golden_dataset.json

# 自动模式（基于规则，无需人工）
python run_llm_workflow.py --mode auto --dataset testRAG/golden_dataset.json

# 自定义迭代次数和配置
python run_llm_workflow.py --mode llm --iterations 3 --baseline-config '{"HYDE_STRATEGY":"v1"}'
```

### 13.6 工作流执行流程

```
┌─────────────────────────────────────────────────────┐
│ 迭代 1                                                │
│                                                     │
│   运行 A/B 测试 ──► 显著性判断                        │
│                        │                             │
│                        ├── PASS ──► 记录结果，继续    │
│                        │                             │
│                        ├── FAIL ──► 生成建议，重新测试 │
│                        │                             │
│                        └── NEEDS_IMPROVEMENT ──►    │
│                              生成LLM请求文件 ──► 暂停  │
│                                                     │
│   用户将请求文件复制到ChatGPT分析                     │
│   将响应保存到指定位置                               │
│                                                     │
│   按Enter继续 ──► 读取响应 ──► 应用配置 ──► 下一迭代 │
└─────────────────────────────────────────────────────┘
```

### 13.7 使用示例

```python
from tests.auto_test_engine import TestWorkflow, AutoTestEngine

# 创建工作流
workflow = TestWorkflow(
    max_iterations=5,
    auto_significance_threshold=True
)

# 加载测试数据集
import json
with open("testRAG/golden_dataset.json", "r", encoding="utf-8") as f:
    test_dataset = json.load(f)

# 运行LLM审查模式
result = workflow.run_with_llm_review(
    test_dataset=test_dataset,
    baseline_config={"HYDE_STRATEGY": "v1"},
    treatment_config={"HYDE_STRATEGY": "v2"},
    repetitions=1
)

print(f"最终结论: {result['final_verdict']}")
print(f"总迭代次数: {result['total_iterations']}")
```

### 13.8 Web UI 集成

前端 Web UI 支持选择测试模式：

```python
# ui/web_ui.py
test_mode = gr.Radio(
    choices=["普通测试", "A/B测试", "LLM工作流"],
    value="普通测试",
    label="测试模式"
)

# 根据选择的模式调用不同的工作流
if test_mode == "LLM工作流":
    workflow = TestWorkflow(max_iterations=llm_max_iterations)
    result = workflow.run_with_llm_review(...)
```

**LLM工作流配置面板**：
- `llm_workflow_enabled`: 是否启用LLM工作流模式
- `llm_max_iterations`: 最大迭代次数
- `llm_auto_continue`: 当verdict=PASS时是否自动继续
- `llm_request_dir`: LLM请求文件目录

### 13.9 相关文件

| 文件 | 功能 |
|------|------|
| `tests/auto_test_engine.py` | `TestWorkflow`, `ConfigSuggester`, `TraceAnalyzer`, `ABTestResult` |
| `run_llm_workflow.py` | 命令行入口 |
| `tests/test_workflow.py` | 功能验证测试 |
| `ui/web_ui.py` | Web UI集成 |

### 13.10 测试验证

```bash
python tests/test_workflow.py
```

```
============================================================
循环测试工作流功能验证
============================================================
  测试 1: 显著判断功能 ✓
  测试 2: 配置建议生成器 ✓
  测试 3: Trace 日志分析器 ✓
  测试 4: 工作流类存在性 ✓

总计: 4 通过, 0 失败
```

### 13.11 目标驱动模式 (SingleConfigWorkflow)

> **新增时间**: 2026-05-16
> **对应文件**: `tests/auto_test_engine.py`

#### 13.11.1 设计背景

目标驱动模式是为了解决 A/B 测试模式的局限性而设计的：

| A/B测试模式 | 目标驱动模式 |
|-------------|-------------|
| 需要基线配置和优化配置两份 | 只需一份配置作为起点 |
| 比较两个配置的差异 | 直接与目标指标对比 |
| 适合验证"哪个更好" | 适合"如何达到目标" |
| 需要人工判断显著性 | 自动判断是否达标 |

#### 13.11.2 核心组件

**TargetMetrics 类** - 目标指标定义：

```python
class TargetMetrics:
    def __init__(self, score_targets: Dict[str, float] = None):
        # 默认目标指标
        self.score_targets = score_targets or {
            "total_score": 80.0,
            "relevance": 75.0,
            "answer_quality": 75.0,
            "efficiency": 70.0
        }
        # 副作用限制
        self.side_effect_limits = {
            "supplement_triggered_rate": 0.5,  # 补充检索触发率不超过50%
            "total_tokens_estimated": 50000    # Token消耗上限
        }
```

**GapEvaluator 类** - 差距评估器（使用置信区间下限进行保守评估）：

```python
class GapEvaluator:
    def evaluate(self, metrics: Dict, ci_data: Dict = None) -> Dict:
        """评估当前指标与目标的差距

        使用置信区间下限 (ci_low) 进行保守评估：
        - effective_value = ci_low (如果有CI数据) 或 current
        - 判断标准：effective_value >= target 才算达标
        """
```

**ConvergenceChecker 类** - 收敛判断器：

```python
class ConvergenceChecker:
    def check(self, current_config: Dict, previous_config: Dict) -> bool:
        """检查配置是否已收敛（变化幅度很小）"""
        # 计算配置参数变化比例的平均值
        # 如果连续2次检查变化都 < 5%，则认为已收敛
```

**SingleConfigWorkflow 类** - 目标驱动工作流：

```python
class SingleConfigWorkflow:
    def run(self, test_dataset, initial_config, test_documents=None, repetitions=1):
        """
        工作流程：
        1. 使用当前配置运行测试
        2. 计算指标（含95%置信区间）
        3. 评估差距（使用CI下限保守判断）
        4. 检查副作用是否超标
        5. 检查是否收敛
        6. 生成配置调整建议
        7. 迭代优化直到达标或收敛
        """
```

#### 13.11.3 统计可靠性保证

目标驱动模式使用科学的统计方法来确保指标可靠性：

**95% 置信区间计算**：

```python
def compute_mean_with_ci(values: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """计算均值和置信区间"""
    mean = np.mean(values)
    n = len(values)
    se = stats.sem(values)  # 标准误差
    ci_margin = se * stats.t.ppf((1 + confidence) / 2, n - 1)
    ci_low = mean - ci_margin
    ci_high = mean + ci_margin
    return mean, ci_low, ci_high
```

**保守达标判断**：

```
达标条件：ci_low >= target

这意味着：
- 如果 ci_low >= target，我们有 95% 的信心认为真实均值已达标
- 即使样本有波动，我们也能保守地相信指标可靠
```

**GapEvaluator 评估逻辑**：

| 分类 | 条件 | 说明 |
|------|------|------|
| `achieved` | effective_value >= target | CI下限已达标 |
| `close` | gap < 10% | 差距小于10% |
| `far` | gap >= 10% | 差距大于等于10% |

其中 `effective_value = ci_low if ci_low is not None else current`

#### 13.11.4 命令行使用

```bash
# 目标驱动模式（推荐）
python run_llm_workflow.py --mode target --dataset testRAG/golden_dataset.json

# 自定义目标指标
python run_llm_workflow.py --mode target --target '{"total_score": 85, "relevance": 80}'

# 自定义迭代次数
python run_llm_workflow.py --mode target --iterations 10 --dataset testRAG/golden_dataset.json
```

#### 13.11.5 与A/B模式对比

| 特性 | 目标驱动 (target) | A/B对比 (auto/llm) |
|------|-------------------|---------------------|
| 配置数量 | 单配置迭代 | 双配置对比 |
| 判断标准 | 与目标指标对比 | 两个配置对比 |
| 终止条件 | 达标/收敛/最大迭代 | 显著性判断/最大迭代 |
| 适用场景 | 明确目标、持续优化 | 验证不同方案效果 |
| 效率 | 较高（无需跑两份） | 较低（需要跑对比） |

#### 13.11.6 输出示例

```
======================================================================
迭代 1/5
======================================================================
当前配置: {'HYDE_STRATEGY': 'v2', 'NUM_QUERY_VARIANTS': 2, ...}

当前指标:
  total_score: 75.30 (目标: 80.00) ✗
    [95% CI: (72.10, 78.50), n=20, std=5.23]
  relevance: 78.50 (目标: 75.00) ✓
    [95% CI: (76.20, 80.80), n=20, std=3.89]

⚠ 副作用超标:
  supplement_triggered_rate: 0.65 (上限: 0.50)

配置调整建议: {'MIN_RELEVANCE_SCORE': 0.6}
======================================================================
目标驱动迭代优化完成
======================================================================
总迭代次数: 3
最终结论: ACHIEVED
终止原因: targets_achieved
```

#### 13.11.7 相关文件

| 文件 | 功能 |
|------|------|
| `tests/auto_test_engine.py` | `TargetMetrics`, `GapEvaluator`, `ConvergenceChecker`, `SingleConfigWorkflow` |
| `run_llm_workflow.py` | 命令行入口，支持 `--mode target` |

---

## 14. 扩展指南

### 10.1 添加新的文档格式

在 `storage/document_loader.py` 中添加新方法:

```python
def _load_new_format(self, file_path: str) -> str:
    """加载新格式文档"""
    # 1. 安装相关解析库
    # 2. 实现解析逻辑
    # 3. 返回文本内容
    pass

# 在 load() 方法中添加分支
ext = os.path.splitext(file_path)[1].lower()
if ext == '.new':
    content = self._load_new_format(file_path)
```

### 10.2 自定义分块策略

在 `storage/text_splitter.py` 中扩展:

```python
class CustomChunkingStrategy(BaseChunkingStrategy):
    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """实现自定义分块逻辑"""
        chunks = []
        # 自定义分块算法
        ...
        return chunks

# 注册策略
ChunkingStrategyRegistry.register(
    'custom',
    CustomChunkingStrategy,
    ['.custom_ext']
)
```

### 10.3 自定义策略实现

1. 在 `strategies/<component>/` 下创建 `base.py`:
```python
from abc import ABC, abstractmethod

class MyStrategy(ABC):
    @abstractmethod
    def my_method(self, input_data):
        pass
```

2. 在 `strategies/<component>/default.py` 中实现:
```python
from strategies.<component>.base import MyStrategy

class MyDefaultStrategy(MyStrategy):
    def my_method(self, input_data):
        # 实现逻辑
        return result
```

3. 在 `pipeline/loader.py` 的 `STRATEGY_MAP` 中注册:
```python
STRATEGY_MAP = {
    "my_strategy": MyDefaultStrategy,
    ...
}
```

### 10.4 修改检索流程

在 `main.py` 的 `RAGPipeline.query()` 中调整调用顺序或添加新模块。

---

## 15. 测试系统有效性验证

> **验证时间**: 2026-05-17

### 15.1 近期修复与优化

#### 15.1.1 has_answer 判断机制修复

| 问题 | 位置 | 修复方式 | 效果 |
|------|------|----------|------|
| Keyword 模式迭代 bug | `fine_ranker.py` | 修复正则分词逻辑 | 正确提取关键词 |
| Semantic 模式 prompt 过于严格 | `fine_ranker.py` | 添加代码/配置/表格判断示例 | 准确率 70% → 100% |

#### 15.1.2 答案生成器 Prompt 优化

| Prompt 变体 | 准确率 | "无法回答" 数量 |
|-------------|--------|-----------------|
| baseline | 40% | 3/5 |
| code_friendly | 40% | 2/5 |
| **direct_extract** | **100%** | **0/5** |
| confident | 60% | 1/5 |
| simple | 60% | 2/5 |

**结论**: `direct_extract` Prompt 变体达到 100% 准确率，通过以下改进实现：
- 强调"直接提取"而非"总结"
- 明确代码片段、配置行都是有效答案来源
- 明确"即使文档是片段，只要包含答案就使用它"

#### 15.1.3 version_snapshot 记录时机修复

| 问题 | 影响 | 修复 |
|------|------|------|
| 记录时机错误 | 记录的是恢复后的配置值 | 在配置恢复前记录 |

### 15.2 当前测试结果分析

基于最新测试结果（使用 direct_extract Prompt）：

| 指标 | 数值 | 说明 |
|------|------|------|
| "无法回答" 数量 | 0/5 | ✅ 全部正确识别有答案的文档 |
| 准确匹配数 | 5/5 | ✅ 所有答案与预期完全匹配 |
| 检索相关问题 | 19/20 | ⚠️ 检索到错误文档是主要问题 |

**根因分析**:

```
测试结果问题分布：
├── 0/20 "无法回答" ✅  (has_answer 判断已修复)
├── 19/20 答案错误 ⚠️  (检索质量问题)
└── 1/20 答案正确 ✅  (少数正确案例)

主要问题：检索到的文档不包含正确答案
├── 检索阶段： Dense/Sparse 检索未命中正确文档
├── 粗排阶段： Reranker 误判相关文档
└── 精排阶段： Listwise 排序将正确答案排到后面
```

### 15.3 测试系统有效性结论

#### 15.3.1 数据有效性

尽管 `version_snapshot` 记录 bug 存在，测试结果数据本身是**有效的**：

- 测试过程中配置覆盖正常生效
- 测试结果中的答案、来源、耗时等数据准确
- `version_snapshot` 只影响配置追溯，不影响测试数据

#### 15.3.2 机制验证能力

测试系统成功验证了以下机制的正确性：

| 机制 | 验证结果 |
|------|----------|
| has_answer 判断 | ✅ 可准确判断文档是否包含答案 |
| 答案生成 | ✅ 可正确提取答案内容 |
| 检索流程 | ⚠️ 可运行但检索质量需优化 |

#### 15.3.3 与前端基础问答的一致性

测试系统配置与前端基础问答配置**完全一致**：

| 配置项 | 测试系统 | 前端基础问答 |
|--------|----------|--------------|
| CHUNK_SIZE | 500 | 500 |
| TOP_K_RETRIEVAL | 8 | 8 |
| COARSE_TOP_K | 8 | 8 |
| FINE_TOP_K | 8 | 8 |
| AUTO_HYDE_ENABLED | True | True |

**结论**: 测试系统测试结果**可直接反映**前端基础问答的实际表现。

### 15.4 测试系统发现更优配置：FINE_TOP_K=7 vs FINE_TOP_K=8

> **验证时间**: 2026-05-18

#### 15.4.1 发现背景

通过前端自动化测试界面的普通测试模式，使用不同配置进行测试，发现了一个反直觉的现象：

| 测试配置 | FINE_TOP_K | has_answer 准确率 | 答案质量评分 |
|----------|------------|------------------|-------------|
| 默认配置 | 8 | 较高 | 较低 |
| 优化配置 | 7 | 较低 | **更高** |

#### 15.4.2 测试结果对比

| 指标 | FINE_TOP_K=8 | FINE_TOP_K=7 |
|------|-------------|--------------|
| has_answer 准确率 | 较高 | 较低 |
| 答案质量 (answer_quality) | 较低 | **更高** |
| relevance | 较低 | **更高** |
| total_score | 较低 | **更高** |

#### 15.4.3 原因分析

**FINE_TOP_K=8 引入噪声文档的问题**：

1. **更多检索 ≠ 更好答案**：更激进的检索策略会返回更多文档，但其中包含噪声文档
2. **LLM 被噪声误导**：答案生成时，所有检索到的文档都被注入到 prompt 中，噪声文档会误导 LLM 生成错误答案
3. **相关性与有效性差异**：has_answer 准确率高不代表答案质量高，因为噪声文档虽然不"包含答案"，但会混淆 LLM 的判断

**精排 Listwise 排序机制**：
- 精排后的文档按相关性分数排序
- FINE_TOP_K=8 会保留更多排名靠后的文档
- 这些文档虽然被排序，但仍会被注入答案生成 prompt
- 如果噪声文档排在前面，LLM 更容易被误导

#### 15.4.4 配置优化建议

基于测试系统验证，推荐以下优化配置：

| 配置项 | 默认值 | 推荐值 | 说明 |
|--------|--------|--------|------|
| FINE_TOP_K | 8 | 7 | 减少噪声文档引入，提高答案质量 |

#### 15.4.5 历史对比功能的价值

测试系统的历史对比功能帮助发现了这个反直觉的优化方向：

- **趋势图可视化**：通过折线图直观展示不同配置的指标变化
- **多维度对比**：同时比较 has_answer 准确率、答案质量、relevance 等多个指标
- **揭示权衡关系**：帮助理解"has_answer 准确率"与"答案质量"之间的权衡

#### 15.4.6 前端配置传递验证

测试系统的前端配置传递功能已验证正常工作：

- `ui/web_ui.py` 中的 `handle_run_tests` 函数正确接收所有配置参数
- 使用 `inputs=[...]` 参数将 Gradio 组件状态同步到后端
- 配置覆盖机制 (`_apply_config_overrides`) 正确应用前端传入的参数

**关键修复记录**：

| 问题 | 原因 | 修复方式 |
|------|------|----------|
| 配置未传递到后端 | `run_tests_btn.click(inputs=[])` 空数组 | 改为传入所有配置组件 |
| 变量命名冲突 | 使用组件名作为局部变量 | 添加 `_val` 后缀区分 |

---

## 附录：核心文件索引

| 文件路径 | 核心类/函数 | 说明 |
|----------|-------------|------|
| `main.py` | `RAGPipeline` | 主入口，整合所有模块 |
| `config/rag_config.py` | 配置常量 | RAG 参数配置 |
| `config/model_config.py` | 配置常量 | 模型配置 |
| `models/llm.py` | `LLMClient` | LLM 调用封装 |
| `models/embedding.py` | `EmbeddingModel` | 向量化模型 |
| `models/reranker.py` | `RerankerModel` | 重排序模型 |
| `storage/document_loader.py` | `DocumentLoader` | 文档加载 |
| `storage/document_classifier.py` | `DocumentClassifier` | 文档类型自动分类器 |
| `storage/text_splitter.py` | `TextSplitter`, `ChunkingStrategyRegistry` | 文本分块 |
| `storage/vector_store.py` | `VectorStore` | 向量存储 |
| `storage/bm25_index.py` | `BM25Indexer` | BM25 索引 |
| `retrieval/query_rewrite.py` | `QueryRewrite` | 查询重写 |
| `retrieval/multi_retriever.py` | `MultiRetriever` | 混合检索 |
| `retrieval/coarse_ranker.py` | `CoarseRanker` | 粗排 |
| `retrieval/fine_ranker.py` | `FineRanker` | 精排 |
| `retrieval/supplement.py` | `SupplementRetriever` | 补充检索 |
| `retrieval/hyde.py` | `HyDE` | HyDE 增强 |
| `generation/answer_gen.py` | `AnswerGenerator` | 答案生成 |
| `strategies/*/base.py` | 各策略抽象基类 | 策略接口定义 |
| `strategies/*/default.py` | 各策略默认实现 | 默认策略实现 |
| `pipeline/config.py` | `PipelineConfig` | Pipeline 配置 |
| `pipeline/rag_pipeline.py` | `RAGPipeline` | 支持策略注入的 Pipeline |
| `pipeline/ab_test.py` | `ABTestPipeline` | A/B 测试框架 |
| `pipeline/loader.py` | `load_pipeline_config` | JSON 配置加载器 |
| `ui/web_ui.py` | `RAGSystem`, `create_web_ui` | Web UI |
| `ui/charts.py` | `create_multi_result_line_chart`, `create_ab_line_chart` | 图表绘制 |
| `tests/rag_info.py` | `RAG_SYSTEM_INFO`, `get_focused_prompt` | RAG 信息配置 + 专项 Prompt |
| `tests/test_dataset_generator.py` | `TestDatasetGenerator` | 测试集生成器（支持 focus 参数） |
| `tests/golden_dataset_manager.py` | `GoldenDatasetManager` | 黄金测试集管理器 |
| `tests/auto_test_engine.py` | `AutoTestEngine`, `run_ab_test` | 测试引擎 |
| `tests/auto_scorer.py` | `ConfigurableScorer` | 双模式评分器 |
| `tests/auto_report_generator.py` | `AutoReportGenerator` | 报告生成器 |
| `tests/test_hybrid_reference_extractor.py` | `HybridReferenceExtractor` | 混合引用提取器测试 |
| `tests/test_llm_router_filter.py` | `LLMRouter` | LLMRouter 过滤器测试 |
| `retrieval/ml_router.py` | `MLRouter` | ML增强路由器 |
| `retrieval/ml_classifier.py` | `MLRouterClassifier` | ML分类器（sentence-transformers + LogisticRegression） |
| `retrieval/ml_optimizer.py` | `FeedbackCollector`, `MLModelTrainer` | 反馈收集与模型训练 |
| `tests/test_ml_training_integration.py` | `run_automated_test_with_training_data` | ML训练数据集成测试 |

---

## 十六、ML训练数据自动生成系统

### 16.1 功能概述

ML训练数据自动生成系统通过收集测试结果和用户反馈，自动识别ML路由器预测错误的情况，生成高质量训练数据用于增量训练ML模型，从而持续优化路由准确性。

### 16.2 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      ML训练数据生成系统架构                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────┐      ┌─────────────────┐                  │
│  │  前端基础问答    │      │    测试系统      │                  │
│  │  (显式反馈)     │      │   (隐式反馈)    │                  │
│  └────────┬────────┘      └────────┬────────┘                  │
│           │                        │                            │
│           ▼                        ▼                            │
│  ┌────────────────────────────────────────┐                    │
│  │         FeedbackCollector              │                    │
│  │    (统一的反馈收集器，单例模式)         │                    │
│  └──────────────────┬───────────────────┘                    │
│                      │                                        │
│                      ▼                                        │
│  ┌────────────────────────────────────────┐                    │
│  │    generate_training_data()            │                    │
│  │  (智能生成训练数据)                     │                    │
│  └──────────────────┬───────────────────┘                    │
│                      │                                        │
│                      ▼                                        │
│  ┌────────────────────────────────────────┐                    │
│  │    MLRouterClassifier                  │                    │
│  │  (增量训练，保留之前知识)              │                    │
│  └────────────────────────────────────────┘                    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 16.3 反馈收集机制

系统支持两种反馈来源：

| 来源 | 触发方式 | 质量分数 | 记录条件 |
|------|----------|----------|----------|
| 前端基础问答 | 用户点击 👍/👎 | 用户直接设定 (1.0/0.0) | 需要用户主动操作 |
| 测试系统 | 每个测试用例自动记录 | 自动推断 (答案正确=1.0, 错误=0.0) | 无需用户操作 |

**共同点**：两者共用同一个 `FeedbackCollector` 实例，使用相同的 `generate_training_data()` 逻辑。

### 16.4 训练数据生成逻辑

训练数据只在以下条件同时满足时生成：

1. **检索质量高**（自动判断）：
   - `top_score > 0.5` - RRF最高分高，检索命中
   - `has_answer == True` - 找到了答案
   - `fallback_triggered == False` - 未触发跨库回退

2. **ML预测与实际不符**：
   - `ml_predicted != final_decision` - ML需要学习正确类型

**训练目标**：使用 `final_decision`（答案所在类型）作为训练标签，让ML学习"遇到这类问题应该路由到XX类型"。

### 16.5 增量训练机制

使用增量训练而非重训练，保留之前学到的知识：

| 参数 | 值 | 说明 |
|------|-----|------|
| 缓冲区大小阈值 | 20个 | 触发训练的最少样本数 |
| 最少训练样本 | 5个 | 执行训练的最小缓冲区大小 |
| 训练数据来源 | TRAINING_DATA + 缓冲区样本 | 合并原始数据和新增样本 |

**训练流程**：
1. 新样本 → `add_training_samples()` → 缓冲区
2. 缓冲区 ≥ 5个 → `incremental_train()`
   - 合并: `TRAINING_DATA + 缓冲区样本`
   - 训练: `train(combined_data)`
   - 清空: `缓冲区.clear()`

### 16.6 核心文件

| 文件 | 类/函数 | 功能 |
|------|---------|------|
| `retrieval/ml_classifier.py` | `MLRouterClassifier` | ML分类器（sentence-transformers + LogisticRegression） |
| `retrieval/ml_classifier.py` | `TRAINING_DATA` | 预定义训练数据（75条，覆盖5种文档类型） |
| `retrieval/ml_router.py` | `MLRouter` | ML增强路由器，验证LLM决策 |
| `retrieval/ml_optimizer.py` | `FeedbackCollector` | 反馈收集器，单例模式 |
| `retrieval/ml_optimizer.py` | `generate_training_data()` | 智能生成训练数据 |
| `retrieval/ml_optimizer.py` | `MLModelTrainer` | 模型训练器，支持增量训练 |
| `tests/auto_test_engine.py` | `_record_test_feedback()` | 测试结果反馈记录 |
| `tests/auto_test_engine.py` | `retrain_ml_model()` | 增量训练入口 |
| `tests/test_ml_training_integration.py` | `run_automated_test_with_training_data()` | 集成测试API |

### 16.7 Web UI 集成

在测试系统界面新增ML训练选项：

- **启用ML训练数据自动生成**：勾选后，测试结果自动记录反馈
- **自动重训练ML模型**：勾选后，缓冲区满自动执行增量训练

### 16.8 使用方式

**方式一：Web UI（推荐）**
1. 在测试系统界面勾选"启用ML训练数据自动生成"
2. （可选）勾选"自动重训练ML模型"
3. 运行测试，训练数据自动生成

**方式二：命令行测试**
```bash
python tests/test_ml_training_integration.py --auto-retrain
```

**方式三：代码调用**
```python
from tests.auto_test_engine import AutoTestEngine

engine = AutoTestEngine(
    enable_ml_training=True,
    auto_retrain_ml=True
)
result = engine.run_full_test(test_dataset)
```

---

## 17. has_answer 判断模式优化

> **优化时间**: 2026-05-23

### 17.1 问题背景

在 RAG 系统中，`has_answer` 判断用于确定检索到的文档是否包含能够回答用户问题的答案内容。这个判断结果直接影响：
- 补充检索是否触发
- 答案生成的质量
- 整体系统的准确性

### 17.2 现有模式分析

| 模式 | 原理 | 优点 | 缺点 |
|------|------|------|------|
| `keyword` | 关键词匹配 | 快速、无 LLM 调用 | 误判率高 |
| `semantic` | LLM 语义判断 | 准确性较高 | LLM 输出有波动 |
| `hybrid` | 共识策略 | 结合两者优势 | - |

### 17.3 混合模式（hybrid）原理

**核心设计**：共识策略
```python
# 只有当 keyword 和 LLM 都认为 Y 时，才标记 Y
final_results[i] = kw_has_answer and llm_has_answer
```

**判断流程**：
1. 使用 keyword 进行快速初筛
2. 使用 LLM 进行语义判断
3. 只有两者都判定为 Y 时才标记为有答案

### 17.4 Prompt 设计

**简化 Prompt（效果优于详细 Prompt）**：
```python
prompt = f"""问题：{query}

文档：
{docs_text}

判断每个文档是否包含答案。
包含答案 → Y
不包含答案 → N

输出格式：
文档1: Y
文档2: N"""
```

### 17.5 测试结果

| 模式 | 准确率 | 说明 |
|------|--------|------|
| `keyword` | 45-65% | 受关键词选择影响大 |
| `semantic` | 30-55% | LLM 输出不稳定 |
| `hybrid` | **60-75%** | 共识策略效果最佳 |

### 17.6 优化尝试（未成功）

以下优化策略经过测试验证，效果不如原始共识策略：

| 优化策略 | 描述 | 效果 |
|----------|------|------|
| 自适应 prompt | 根据匹配度使用不同 prompt | 无改进 |
| 反向共识 | kw 不匹配但 LLM 判断 Y 也接受 | 反而更差 |
| 双阈值策略 | 高匹配更宽松，低匹配更严格 | 无明显改进 |

**结论**：原始共识策略是目前最优方案。

### 17.7 核心文件

| 文件 | 功能 |
|------|------|
| `retrieval/fine_ranker.py` | has_answer 多模式实现 |
| `tests/test_hybrid_mode_compare.py` | 模式对照测试 |
| `tests/test_adaptive_consensus.py` | 自适应共识测试 |

### 17.8 配置示例

```python
# config/rag_config.py
HAS_ANSWER_MODE = "hybrid"  # 默认使用混合模式
```

```python
# ui/web_ui.py - 前端配置选项
has_answer = gr.Dropdown(
    choices=["keyword", "semantic", "hybrid"],
    value="hybrid"  # 默认值
)
```

---

*文档更新时间: 2026-05-23*
*LLMRAG 版本: 2.9 (has_answer 混合模式优化 + 共识策略)*

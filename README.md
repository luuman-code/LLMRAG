# LLMRAG - 本地文档问答系统

[English](#english) | 中文

---

## 项目简介

LLMRAG 是一个完全本地化的检索增强生成（RAG）系统，支持多文档上传、语义搜索和智能问答。系统基于 Ollama 本地部署的 LLM 模型实现，无需调用云端 API，保护数据隐私。

**GitHub**: https://github.com/luuman-code/LLMRAG

---

## 核心特性

| 特性 | 描述 |
|------|------|
| **本地 LLM** | 使用 Ollama 部署的 qwen2.5 系列模型，完全离线运行 |
| **混合检索** | Dense（向量）+ Sparse（BM25）双路检索 + RRF 融合 |
| **多索引路由** | 支持按文档类型（政策/手册/报告等）分类索引和路由检索 |
| **批量 Listwise 精排** | 精排从 N 次调用优化为 1 次批量调用 |
| **增强分块策略** | 上下文窗口 + 语义保持，支持 PDF/Word/Markdown 等多格式 |
| **HyDE 自动触发** | 自动判断推理类问题并触发 HyDE 扩展 |
| **ML 增强路由** | 使用机器学习模型验证和增强 LLM 路由决策 |
| **Gradio Web UI** | 友好的浏览器交互界面 |

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         LLMRAG 系统架构                             │
└─────────────────────────────────────────────────────────────────┘

┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Web UI     │────▶│  RAGPipeline │────▶│   LLM 生成   │
│  (Gradio)   │     │   (main.py)  │     │ (qwen2.5:3b)│
└──────────────┘     └──────────────┘     └──────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   文档加载   │     │  混合检索     │     │   精排评估    │
│   存储模块   │     │ Dense+Sparse │     │ Listwise排序  │
└──────────────┘     │   + RRF      │     └──────────────┘
        │            └──────────────┘            │
        ▼                   │                   ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   ChromaDB   │     │ BM25Indexer │     │    LLM      │
│  + 多索引    │     │ (jieba分词) │     │(qwen2.5:1.5b)│
└──────────────┘     └──────────────┘     └──────────────┘
```

---

## 目录结构

```
LLMRAG/
├── config/                     # 配置模块
│   ├── model_config.py        # 模型配置（OLLAMA_BASE_URL, 模型名称等）
│   ├── multi_index_config.py  # 多索引配置（文档类型、路由规则等）
│   └── rag_config.py          # RAG 参数配置
│
├── models/                     # 模型封装
│   ├── llm.py                 # Ollama LLM 调用封装
│   ├── embedding.py           # Embedding 模型（bge-large-zh-v1.5）
│   └── reranker.py            # Reranker 模型（bge-reranker-base）
│
├── storage/                    # 存储模块
│   ├── document_loader.py     # 文档加载器（PDF/TXT/MD/DOCX）
│   ├── text_splitter.py       # 多策略文本分块
│   ├── vector_store.py        # ChromaDB 向量存储
│   ├── multi_vector_store.py  # 多索引向量存储（按文档类型分库）
│   ├── bm25_index.py          # BM25 稀疏检索索引
│   └── multi_bm25_index.py   # 多索引 BM25
│
├── retrieval/                  # 检索模块
│   ├── query_rewrite.py       # 查询重写（多变体生成）
│   ├── multi_retriever.py     # 混合检索（Dense + Sparse + RRF）
│   ├── coarse_ranker.py       # 粗排（Reranker 打分）
│   ├── fine_ranker.py         # 精排（混合 Listwise + Keyword 排序）
│   ├── hyde.py               # HyDE 伪文档生成
│   ├── query_router.py        # 关键词路由
│   ├── llm_router.py         # LLM 路由
│   ├── ml_router.py          # ML 增强路由
│   ├── routed_retrieval.py    # 路由检索策略
│   └── supplement.py          # 补充检索决策
│
├── generation/                # 生成模块
│   └── answer_gen.py          # 回答生成（基于相关文档）
│
├── ui/                        # UI 模块
│   ├── web_ui.py             # Gradio Web 界面
│   └── charts.py             # 可视化图表
│
├── tests/                     # 测试模块
│   ├── auto_test_engine.py   # 自动测试引擎
│   ├── auto_scorer.py        # 自动评分
│   ├── golden_dataset_manager.py # 金标数据集管理
│   └── test_*.py             # 各类单元测试
│
├── utils/                     # 工具模块
│   └── helpers.py            # 日志配置等辅助函数
│
├── main.py                   # RAGPipeline 主入口
├── run_llm_workflow.py       # LLM 工作流脚本
└── requirements.txt          # 依赖包列表
```

---

## 核心模块详解

### 1. 配置模块 (config/)

#### model_config.py - 模型配置

```python
OLLAMA_BASE_URL = "http://localhost:11434"      # Ollama 服务地址
SMALL_MODEL = "qwen2.5:1.5b-instruct-q4_K_M" # 查询重写/精排用
LARGE_MODEL = "qwen2.5:3b"                     # 回答生成用
EMBEDDING_MODEL = "bge-large-zh-v1.5"          # 向量化模型
RERANKER_MODEL = "bge-reranker-base"            # 重排模型
```

#### rag_config.py - RAG 参数配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | 500 | 文本块大小（字符数） |
| `CHUNK_OVERLAP` | 50 | 块重叠大小 |
| `TOP_K_RETRIEVAL` | 8 | 每路检索返回数量 |
| `NUM_QUERY_VARIANTS` | 2 | 查询变体数量 |
| `RRF_K` | 60 | RRF 融合参数 |
| `COARSE_TOP_K` | 8 | 粗排后保留数量 |
| `FINE_TOP_K` | 8 | 精排后保留数量 |
| `AUTO_HYDE_ENABLED` | True | 自动 HyDE 触发 |
| `HYDE_STRATEGY` | "v2" | HyDE 策略版本 |
| `HAS_ANSWER_MODE` | "hybrid" | 答案判断模式 |
| `ROUTER_TYPE` | "llm" | 路由类型 (keyword/llm) |
| `ML_ROUTING_ENABLED` | True | ML 增强路由 |
| `DYNAMIC_THRESHOLD_ENABLED` | True | 动态阈值 |

#### multi_index_config.py - 多索引配置

支持 5 种文档类型：

| 文档类型 | 关键词 | chunk_size | dense_weight | sparse_weight |
|----------|--------|------------|--------------|---------------|
| policy | 规定、政策、办法、条例 | 300 | 0.3 | 0.7 |
| faq | 如何、怎么、什么、为什么 | 200 | 0.6 | 0.4 |
| manual | 手册、指南、操作、使用说明 | 500 | 0.4 | 0.6 |
| report | 报告、分析、总结、年度 | 800 | 0.5 | 0.5 |
| legal | 法律、条款、约定、协议、合同 | 400 | 0.2 | 0.8 |

---

### 2. 模型模块 (models/)

#### LLM 调用封装 (models/llm.py)

```python
class LLMClient:
    def generate(self, prompt: str, model: str) -> str:
        """同步生成"""
        response = requests.post(f"{self.base_url}/api/generate",
                                json={"model": model, "prompt": prompt})
        return response.json()["response"]
```

#### Embedding 模型 (models/embedding.py)

使用 `bge-large-zh-v1.5` 进行文本向量化，支持批量编码。

#### Reranker 模型 (models/reranker.py)

使用 `bge-reranker-base` 交叉编码器进行相关性重排。

---

### 3. 存储模块 (storage/)

#### 文档加载器 (storage/document_loader.py)

支持多种文档格式：

| 格式 | 库 | 说明 |
|------|-----|------|
| `.pdf` | pypdf | PDF 文档 |
| `.txt` | 内置 | 文本文件 |
| `.md` | 内置 | Markdown 文档 |
| `.docx` | python-docx | Word 文档 |

#### 多策略文本分块 (storage/text_splitter.py)

支持 5 种分块策略：

| 策略 | 适用格式 | 特点 |
|------|----------|------|
| `PDFChunkingStrategy` | .pdf | 布局感知、标题检测、表格保护 |
| `CodeChunkingStrategy` | .py/.js/.java 等 | AST 解析、函数/类级别分块 |
| `MarkdownChunkingStrategy` | .md | 标题层级、代码块、表格保护 |
| `WordChunkingStrategy` | .docx | 样式感知、列表完整性 |
| `GeneralTextChunkingStrategy` | .txt 等 | 句子级分块、上下文保持 |

**Chunk 输出格式**：
```python
{
    "content": "当前块的实际内容",
    "pre_context": "上一块的末尾内容（≤80字符）",
    "heading": "当前块所属的标题路径",
    "chunk_id": "chunk_0",
    "chunk_type": "paragraph|code_block|table|heading|list_item"
}
```

#### BM25 索引 (storage/bm25_index.py / multi_bm25_index.py)

使用 `rank_bm25.BM25Okapi` + `jieba` 中文分词，支持按文档类型建立独立索引。

#### 向量存储 (storage/vector_store.py / multi_vector_store.py)

基于 ChromaDB 持久化存储，支持：
- 按文档类型建立独立 collection
- 线程安全操作
- 混合检索（Dense + BM25 + RRF）

---

### 4. 检索模块 (retrieval/)

#### 查询重写 (retrieval/query_rewrite.py)

生成多种查询变体提升召回率：

| 变体类型 | 说明 |
|----------|------|
| 简洁核心式 | 提取核心实体，去除前缀 |
| 关键词连续式 | BM25 友好的关键词组合 |
| 同义扩展式 | 使用同义词扩展 |

#### HyDE 伪文档 (retrieval/hyde.py)

**自动判断问题类型**：
- `reasoning`（推理类）→ 触发 HyDE
- `factual`（事实类）→ 跳过 HyDE

**两种策略**：
- `v1`：基础 prompt
- `v2`：增强 prompt，保留技术术语

#### 混合检索 (retrieval/multi_retriever.py)

**RRF 融合公式**：
```
RRF_score(d) = Σ weight × 1 / (k + rank_i(d))
```

**按文件格式调整权重**：
```python
FILE_FORMAT_RETRIEVAL_CONFIG = {
    ".pdf":  {"rrf_k": 70, "dense_weight": 0.3, "sparse_weight": 0.7},
    ".docx": {"rrf_k": 60, "dense_weight": 0.5, "sparse_weight": 0.5},
    ".md":   {"rrf_k": 50, "dense_weight": 0.6, "sparse_weight": 0.4},
    ".txt":  {"rrf_k": 55, "dense_weight": 0.5, "sparse_weight": 0.5},
}
```

#### 粗排 (retrieval/coarse_ranker.py)

使用 `bge-reranker-base` 交叉编码器对候选文档打分，保留 top_k。

#### 精排 (retrieval/fine_ranker.py)

**混合 Listwise + Keyword 排序**：

```
final_score = α × keyword_score + (1-α) × llm_score
其中 α = 0.5
```

**答案判断模式** (HAS_ANSWER_MODE)：
- `keyword`：关键词匹配
- `semantic`：LLM 语义判断
- `hybrid`：共识策略（两者都 Y 才 Y）

#### 查询路由 (retrieval/query_router.py / llm_router.py)

| 路由类型 | 说明 |
|----------|------|
| `keyword` | 基于关键词规则匹配 |
| `llm` | 基于本地 LLM 分类 |
| `llm+ml` | LLM 路由 + ML 模型验证 |

**ML 增强路由**：
- 验证 LLM 路由决策
- 动态阈值调整
- 反馈收集优化

---

### 5. 生成模块 (generation/)

#### 回答生成 (generation/answer_gen.py)

基于 `qwen2.5:3b` 生成回答，包含：
- 参考文档上下文
- 答案引用标注
- 来源追溯

---

### 6. UI 模块 (ui/)

#### Gradio Web 界面 (ui/web_ui.py)

功能：
- 文档上传和索引
- 问答交互
- 检索流程可视化
- A/B 测试报告
- 自动测试引擎

---

## 完整检索流程

```
用户提问
    │
    ▼
┌─────────────────────────────────────────┐
│  阶段1: HyDE 自动判断                    │
│  classify_query_type() → reasoning/factual │
│  reasoning → 触发 HyDE                   │
└────────────────┬────────────────────────┘
                 │
    ▼
┌─────────────────────────────────────────┐
│  阶段2: 查询重写 / HyDE 生成              │
│  rewrite() → 多变体查询                  │
│  或 generate_hypothetical_doc()          │
└────────────────┬────────────────────────┘
                 │
    ▼
┌─────────────────────────────────────────┐
│  阶段3: 路由 + 混合检索                   │
│  query_router.route() → 文档类型        │
│  multi_vector_store.hybrid_search()      │
│  Dense + BM25 + RRF 融合               │
└────────────────┬────────────────────────┘
                 │
    ▼
┌─────────────────────────────────────────┐
│  阶段4: 粗排                             │
│  coarse_ranker.rank()                   │
│  BGE-reranker-base 交叉编码器           │
└────────────────┬────────────────────────┘
                 │
    ▼
┌─────────────────────────────────────────┐
│  阶段5: 精排                             │
│  fine_ranker.rank()                     │
│  混合 Listwise + Keyword 排序           │
│  has_answer 检测 (hybrid 模式)          │
└────────────────┬────────────────────────┘
                 │
    ▼
┌─────────────────────────────────────────┐
│  阶段6: 补充检索（必要时）                │
│  supplement.should_retrieve()           │
│  扩展查询 + 增量 Listwise 重排          │
└────────────────┬────────────────────────┘
                 │
    ▼
┌─────────────────────────────────────────┐
│  阶段7: 答案生成                         │
│  answer_generator.generate()            │
│  qwen2.5:3b 生成回答                   │
└─────────────────────────────────────────┘
```

---

## 安装与运行

### 环境要求

- Python 3.10+
- Ollama 已安装并运行
- 至少 8GB 内存（推荐 16GB+）

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/luuman-code/LLMRAG.git
cd LLMRAG

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动 Ollama
ollama serve

# 4. 拉取所需模型
ollama pull qwen2.5:1.5b-instruct-q4_K_M
ollama pull qwen2.5:3b

# 5. 启动服务
python main.py
```

访问 http://localhost:7861

---

## API 使用

```python
from main import RAGPipeline

rag = RAGPipeline()

# 索引文档
result = rag.index_document("path/to/document.pdf")
# 返回: {"success": True, "message": "Successfully indexed X chunks", ...}

# 问答
result = rag.query("Redbook 是什么项目？")
# 返回: RAGResult(answer="...", sources=[...], queries_used=[...])

# 清除知识库
result = rag.clear_index()
```

---

## 配置说明

### 文件格式检索权重

可根据文档类型调整 Dense/Sparse 检索权重：

```python
# rag_config.py
FILE_FORMAT_RETRIEVAL_CONFIG = {
    ".pdf":  {"rrf_k": 70, "dense_weight": 0.3, "sparse_weight": 0.7},  # 关键词优先
    ".md":   {"rrf_k": 50, "dense_weight": 0.6, "sparse_weight": 0.4},  # 语义优先
}
```

### 多索引启用

```python
# rag_config.py
MULTI_INDEX_ENABLED = True      # 启用多索引
ROUTER_TYPE = "llm"            # 使用 LLM 路由
ML_ROUTING_ENABLED = True      # 启用 ML 增强
```

---

## 依赖包

```
langchain>=0.1.0
langchain-community>=0.0.20
chromadb>=0.4.22
sentence-transformers>=2.2.0
transformers>=4.35.0
gradio>=4.0.0
requests>=2.31.0
python-dotenv>=1.0.0
pypdf>=3.17.0
python-docx>=1.1.0
numpy>=1.24.0
rank-bm25>=0.2.2
jieba>=0.42.1
pytest>=7.0.0
```

---

## 测试系统

LLMRAG 提供完整的**自动化 RAG 系统测试**功能，支持自动生成测试集、自动评分和详细报告生成。

### 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      测试系统架构                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────┐                                            │
│  │  rag_info.py    │  RAG系统信息配置、Prompt模板、LLM配置        │
│  └────────┬────────┘                                            │
│           │                                                      │
│  ┌────────▼────────┐                                            │
│  │ test_dataset_   │  测试集生成器                                │
│  │ generator.py   │  - 读取文档                                  │
│  └────────┬────────┘  - 调用LLM生成测试问题                       │
│           │          - 输出标准化JSON                             │
│           │                                                      │
│  ┌────────▼────────┐                                            │
│  │ auto_test_      │  测试引擎                                    │
│  │ engine.py      │  - 遍历问题调用RAG                           │
│  └────────┬────────┘  - 收集回答/来源/耗时                        │
│           │          - 调用评分器                                  │
│           │                                                      │
│  ┌────────▼────────┐                                            │
│  │ auto_scorer.py │  双模式评分器                                │
│  └────────┬────────┘  - 本地(qwen2.5:3b) / 云端(DeepSeek)        │
│           │                                                      │
│  ┌────────▼────────┐                                            │
│  │ auto_report_    │  报告生成器                                  │
│  │ generator.py   │  - 纯数据组装，无LLM调用                      │
│  └─────────────────┘  - 输出Markdown报告                          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 核心模块

| 模块 | 文件 | 功能 |
|------|------|------|
| **测试集生成器** | `tests/test_dataset_generator.py` | 基于文档自动生成测试问题 |
| **测试引擎** | `tests/auto_test_engine.py` | 自动化运行测试、收集结果 |
| **双模式评分器** | `tests/auto_scorer.py` | 本地/云端 LLM 评分 |
| **报告生成器** | `tests/auto_report_generator.py` | 生成 Markdown 分析报告 |
| **RAG 信息配置** | `tests/rag_info.py` | 系统信息、Prompt 模板 |

### 评分指标体系

| 指标 | 权重 | 说明 |
|------|------|------|
| `relevance` | 25% | 回答与问题的相关程度 |
| `efficiency` | 25% | 检索和回答效率 |
| `answer_quality` | 25% | 答案准确性、完整性 |
| `retrieval_quality` | 25% | 检索结果相关性 |

### 测试问题分类

**按类别分布**：
- `basic_info` (25%) - 基本信息查询
- `topic_related` (25%) - 主题相关问题
- `comprehensive` (30%) - 综合分析问题
- `advanced` (20%) - 高级应用问题

**按问题类型**：
- `factual` (25%) - 事实类问题
- `comprehension` (20%) - 理解类问题
- `analysis` (20%) - 分析类问题
- `reasoning` (20%) - 推理类问题
- `evaluation` (15%) - 评估类问题

**按 RAG 阶段**：
- `retrieval` (40%) - 检索相关
- `ranking` (30%) - 排序相关
- `generation` (30%) - 生成相关

### 根因分类

| 根因类型 | 说明 |
|----------|------|
| `retrieval_failure` | 检索到的文档与问题不相关或缺失关键信息 |
| `ranking_failure` | 检索到了相关文档但排序靠后 |
| `generation_failure` | 检索到了正确内容，但答案生成不准确 |
| `multi_aspect_failure` | 多个 RAG 环节同时出现问题 |

### Web UI 测试界面

```
┌──────────────────────────────────────────────────────────────┐
│  [基础问答] [自动化测试]                                      │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Tab 1: 基础问答                                              │
│  - 知识库管理：上传文档、索引、清除                             │
│  - 问答交互：输入问题、提交、查看回答和来源                      │
│  - 耗时指标：各RAG环节耗时                                    │
│                                                              │
│  Tab 2: 自动化测试                                            │
│  - 文档上传/选择                                              │
│  - 测试集：生成新测试集 / 使用已有测试集                         │
│  - 评分器配置：本地LLM / 云端LLM                              │
│  - 运行测试                                                   │
│  - 生成报告                                                   │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### 查询解析机制测试

| 测试文件 | 功能 |
|----------|------|
| `tests/test_query_parse_retrieval.py` | 验证 Query 解析机制 |
| `tests/test_graded_filter.py` | 验证分级过滤机制 |
| `tests/test_enhanced_filter_fallback.py` | 验证增强型过滤器后备机制 |

**测试目标**：
1. 验证 Query 解析机制能否精准识别文档类型
2. 验证引用提取（文档/章节/关键词）准确性
3. 验证检索范围缩减效果
4. 验证增强型过滤器后备机制是否有效触发
5. 验证路由开销是否可控

---

### 历史对比与趋势图

LLMRAG 提供**历史测试结果对比**功能，支持多维度性能趋势分析和 A/B 测试对比。

#### 图表类型 (`ui/charts.py`)

| 图表函数 | 功能 |
|----------|------|
| `create_multi_result_line_chart` | 多文件折线图 - 对比多个测试结果 |
| `create_ab_line_chart` | A/B 对比折线图 - Baseline vs Treatment |
| `plot_routing_accuracy_by_type` | 路由准确率柱状图 - 按文档类型显示 |
| `plot_cross_type_comparison` | 跨类型对比图 - 不同文档类型的指标分组对比 |

#### 趋势图指标

| 指标 | 说明 |
|------|------|
| `relevance` | 相关性 - 回答与问题的相关程度 |
| `efficiency` | 效率 - 检索和回答效率 |
| `answer_quality` | 答案质量 - 答案准确性、完整性 |
| `retrieval_quality` | 检索质量 - 检索结果相关性 |
| `total_score` | 总分 - 四项指标的平均值 |

#### 历史对比界面

```
┌──────────────────────────────────────────────────────────────┐
│  历史对比                                                    │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  文件上传: [拖拽或点击上传测试结果文件]                        │
│                                                              │
│  已加载文件: { file_1: "result_20260528.json", ... }        │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │              历史测试结果对比 (折线图)                     │ │
│  │                                                        │ │
│  │  分数                                                 │ │
│  │   │    ●───●  Baseline                                │ │
│  │   │  ●───●───●  Treatment                            │ │
│  │   └──────────────────────────────────                  │ │
│  │       相关性 效率  答案  检索  总分                     │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  清除所有已加载文件                                          │
└──────────────────────────────────────────────────────────────┘
```

#### 测试模式

| 模式 | 说明 |
|------|------|
| **普通测试** | 单次测试，生成测试报告 |
| **A/B 对比测试** | 双配置对比，评估不同配置效果 |
| **目标驱动** | 单配置迭代优化，自动调参 |

#### 对比报告生成

- **普通测试对比**：对比两个历史测试结果，生成 Markdown 报告
- **A/B 测试对比**：生成详细的 A/B 对比报告，包含统计显著性分析

---

## License

MIT License

---

## English Version {#english}

# LLMRAG - Local Document Q&A System

LLMRAG is a fully local Retrieval-Augmented Generation (RAG) system supporting multi-document upload, semantic search, and intelligent Q&A. Based on Ollama local LLM deployment, no cloud API required.

## Features

- **Local LLM**: qwen2.5 series models via Ollama, fully offline
- **Hybrid Retrieval**: Dense (vector) + Sparse (BM25) with RRF fusion
- **Multi-Index Routing**: Document-type based indexing and routing
- **Batch Listwise Fine-ranking**: N calls → 1 batch call
- **Enhanced Chunking**: Context preservation, multi-format support
- **Auto HyDE**: Reasoning-type query detection and trigger
- **ML-Enhanced Routing**: Machine learning validation of routing decisions
- **Gradio Web UI**: User-friendly browser interface

## Quick Start

```bash
pip install -r requirements.txt
ollama serve
python main.py
```

Visit http://localhost:7861

# LLMRAG - 本地文档问答系统

一个基于本地 LLM 的检索增强生成（RAG）系统，支持多文档上传、语义搜索和智能问答。

---

## 一、项目概述

LLMRAG 是一个完全本地化的 RAG 系统，无需调用云端 API，通过 Ollama 本地部署的 LLM 模型实现文档理解与问答。

### 核心特性

- **本地 LLM**：使用 Ollama 部署的 qwen2.5 系列模型，完全离线运行
- **混合检索**：Dense（向量）+ Sparse（BM25）双路检索 + RRF 融合，提升检索召回率
- **批量 Listwise 精排**：精排从 N 次调用优化为 1 次批量调用，提升效率
- **增强分块策略**：上下文窗口 + 语义保持，包含 pre_context 和 heading 信息
- **智能补充**：当检索结果不足时，自动扩展查询
- **HyDE 自动触发**：按需自动判断推理类问题并触发 HyDE 扩展
- **多文档支持**：支持追加多个文档，统一管理知识库
- **Gradio Web UI**：友好的浏览器交互界面

---

## 二、系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        LLMRAG 系统架构                            │
└─────────────────────────────────────────────────────────────────┘

┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Web UI     │────▶│  RAGPipeline │────▶│   LLM 生成   │
│  (Gradio)   │     │   (main.py)  │     │ (qwen2.5:3b) │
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
│  + BM25索引  │     │ (Sparse)    │     │(qwen2.5:1.5b)│
└──────────────┘     └──────────────┘     └──────────────┘
```

---

## 三、目录结构

```
LLMRAG/
├── config/                     # 配置模块
│   ├── model_config.py        # 模型配置（OLLAMA_BASE_URL, 模型名称等）
│   └── rag_config.py          # RAG 参数配置（chunk_size, top_k 等）
│
├── models/                     # 模型封装
│   ├── llm.py                 # Ollama LLM 调用封装
│   ├── embedding.py           # Embedding 模型（bge-large-zh-v1.5）
│   └── reranker.py            # Reranker 模型（bge-reranker-base）
│
├── storage/                    # 存储模块
│   ├── document_loader.py     # 文档加载器（PDF/TXT/MD/DOCX）
│   ├── text_splitter.py       # 增强分块（上下文窗口 + 语义保持）
│   ├── vector_store.py         # ChromaDB 向量存储 + BM25 索引
│   └── bm25_index.py          # BM25 稀疏检索索引
│
├── retrieval/                  # 检索模块
│   ├── query_rewrite.py       # 查询重写（生成多个查询变体）
│   ├── multi_retriever.py     # 混合检索（Dense + Sparse + RRF）
│   ├── coarse_ranker.py       # 粗排（Reranker 打分）
│   ├── fine_ranker.py         # 精排（批量 Listwise 排序）
│   ├── supplement.py          # 补充检索决策
│   └── hyde.py               # HyDE 伪文档（自动触发）
│
├── generation/                # 生成模块
│   └── answer_gen.py          # 回答生成（基于相关文档生成答案）
│
├── ui/                        # UI 模块
│   └── web_ui.py             # Gradio Web 界面
│
├── utils/                     # 工具模块
│   └── helpers.py            # 日志配置等辅助函数
│
├── tests/                     # 单元测试
│
├── data/                     # 数据目录
│   ├── docs/                # 上传文档存储
│   └── chroma_db/           # ChromaDB 持久化数据
│
├── main.py                   # 主入口，RAGPipeline 整合所有模块
└── requirements.txt          # 依赖包列表
```

---

## 四、核心优化特性

### 4.1 混合检索（Dense + Sparse + RRF）

**问题背景**：纯向量检索（Dense）对关键词不敏感，如查询"qwen2.5:7b"可能匹配到"qwen2.5:1.5b"。

**解决方案**：
- **Dense 检索**：使用 bge-large-zh-v1.5 向量模型，捕捉语义相似度
- **Sparse 检索**：使用 BM25 算法，精确匹配关键词
- **RRF 融合**：Reciprocal Rank Fusion，公式 `score += 1 / (k + rank)` 合并结果

**代码位置**：`storage/bm25_index.py`, `retrieval/multi_retriever.py`

```python
# 多路检索流程
for query in queries:
    # Dense 检索（向量相似度）
    dense_results = vector_store.search(query, top_k=top_k * 2)

    # Sparse 检索（BM25 关键词匹配）
    bm25_results = vector_store.search_bm25(query, top_k=top_k * 2)

    # RRF 融合
    for i, doc in enumerate(dense_results):
        score += 1 / (RRF_K + i)
    for i, doc in enumerate(bm25_results):
        score += 1 / (RRF_K + i)
```

### 4.2 批量 Listwise 精排

**问题背景**：原精排实现对每个文档块单独调用 LLM（N 个文档 = N 次调用），效率低。

**解决方案**：批量 Listwise 排序，一次调用完成所有文档排序。

**代码位置**：`retrieval/fine_ranker.py`

**执行模型**：`qwen2.5:1.5b-instruct-q4_K_M`（通过 Ollama 本地推理）

```python
# 优化前：N 次调用
for doc in documents:
    score = llm.evaluate(doc)  # N 次 API 调用

# 优化后：1 次批量调用
prompt = f"""问题：{query}

文档：
1. {chunk_1}
2. {chunk_2}
...
n. {chunk_n}

请按相关性从高到低排序，输出文档编号，用逗号分隔。
例如输出：5,1,7,3,2,8,4,6

只输出编号，不要其他内容。"""

response = llm.generate(prompt, model=model_config.SMALL_MODEL)  # 1 次 API 调用
# 模型返回排序后的编号序列，如 "5,1,7,3,2,8,4,6"
```

**执行流程**：
1. 将候选文档（最多 8 个）截断至 600 字符
2. 组装为 Listwise prompt，一次性发给 LLM
3. LLM 返回逗号分隔的文档编号（如 `5,1,7,3,2,8,4,6`）
4. 解析编号，按顺序赋予分数（rank 1 → 3分，rank 2 → 2.5分，以此类推）
5. 前 3 名标记为 `has_answer=Y`，其余为 `N`

**效率提升**：~96% 时间节省（从 N 次调用减至 1 次）

### 4.3 增强分块策略（上下文窗口 + 语义保持）

**问题背景**：原分块只按大小切分，丢失了跨块的语义连续性。

**解决方案**：
- **Pre-context**：每个块携带上一块的末尾 80 字符，保证跨块语义连续
- **Heading 感知**：Markdown 标题作为上下文保留
- **句子级分割**：按句子（。！？）切分，保持语义完整

**代码位置**：`storage/text_splitter.py`

```python
# 分块输出格式
{
    "content": "当前块的实际内容",
    "pre_context": "上一块的末尾内容（用于语义连续）",
    "heading": "当前块所属的 Markdown 标题",
    "chunk_id": "chunk_0"
}
```

### 4.4 HyDE 自动触发

**问题背景**：HyDE（生成假想文档）适合推理类问题，但事实类问题直接检索效果更好。

**解决方案**：自动判断问题类型，推理类触发 HyDE，事实类跳过。

**代码位置**：`retrieval/hyde.py`, `rag_config.py`

```python
# 自动判断问题类型
query_type = hyde.classify_query_type(question)
if query_type == "reasoning":
    # 触发 HyDE：生成假想文档加入检索
    hyde_doc = hyde.generate_hypothetical_doc(question)
    queries = [question, hyde_doc]
```

**配置开关**：`rag_config.py` 中 `AUTO_HYDE_ENABLED = True`

---

## 五、核心模块详解

### 5.1 配置模块 (config/)

#### model_config.py - 模型配置

```python
OLLAMA_BASE_URL = "http://localhost:11434"      # Ollama 服务地址
SMALL_MODEL = "qwen2.5:1.5b-instruct-q4_K_M" # 查询重写、精排用
LARGE_MODEL = "qwen2.5:3b"                     # 回答生成用
EMBEDDING_MODEL = "bge-large-zh-v1.5"          # 向量化模型
RERANKER_MODEL = "bge-reranker-base"            # 重排模型
```

#### rag_config.py - RAG 参数配置

```python
CHUNK_SIZE = 500           # 文本块大小（字符数）
CHUNK_OVERLAP = 50        # 块重叠大小
TOP_K_RETRIEVAL = 8       # 每路检索返回数量
NUM_QUERY_VARIANTS = 2     # 查询变体数量
RRF_K = 60                # RRF 融合参数
COARSE_TOP_K = 8          # 粗排后保留数量
FINE_TOP_K = 8            # 精排后保留数量
MIN_RELEVANCE_SCORE = 1    # 相关性阈值（1/2/3）
AUTO_HYDE_ENABLED = True  # 自动 HyDE 触发开关
```

### 5.2 模型模块 (models/)

#### LLM 调用封装 (models/llm.py)

```python
class LLMClient:
    """封装 Ollama API 调用"""

    def generate(self, prompt: str, model: str) -> str:
        """同步生成"""
        response = requests.post(f"{self.base_url}/api/generate",
                                json={"model": model, "prompt": prompt})
        return response.json()["response"]

    def generate_stream(self, prompt: str, model: str) -> Iterator[str]:
        """流式生成"""
        # 返回生成器，逐块返回响应
```

#### Embedding 模型 (models/embedding.py)

```python
class EmbeddingModel:
    """使用 bge-large-zh-v1.5 进行文本向量化"""

    def encode(self, texts: list[str]) -> np.ndarray:
        """将文本编码为向量"""
        # 返回 shape 为 (len(texts), embedding_dim) 的 numpy 数组
        return self.model.encode(texts, convert_to_numpy=True)
```

#### Reranker 模型 (models/reranker.py)

```python
class RerankerModel:
    """使用 bge-reranker-base 进行相关性重排"""

    def rerank(self, query: str, documents: list[str], top_k: int = None):
        """返回 (文档索引, 分数) 列表，按相关性降序排列"""
        pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(pairs)
        # 返回排序后的索引和分数
```

### 5.3 存储模块 (storage/)

#### 文档加载器 (storage/document_loader.py)

```python
class DocumentLoader:
    """支持多种文档格式"""

    def load(self, file_path: str) -> List[Document]:
        """加载文档，返回 Document 列表"""
        # 支持格式: .pdf, .txt, .md, .docx
        # 返回 Document(content: str, metadata: dict)

loader = DocumentLoader()
docs = loader.load("README.md")
```

#### 增强分块 (storage/text_splitter.py)

```python
class EnhancedTextSplitter:
    """增强分块：上下文窗口 + 语义保持"""

    def split_text(self, text: str) -> List[Dict]:
        """
        分块策略：
        1. 按段落分割（\n\n）
        2. 大段落按句子分割（。！？；）
        3. 保留 Markdown 标题作为上下文
        4. 每个块携带上一块的末尾作为 pre_context
        5. Markdown 表格保持完整

        返回: List[Dict]，每个包含：
        - content: 块内容
        - pre_context: 上一块的末尾（80字符）
        - heading: 当前所属标题
        - chunk_id: 块ID
        """
```

#### BM25 索引 (storage/bm25_index.py)

```python
class BM25Indexer:
    """BM25 稀疏检索索引"""

    def __init__(self, persist_path: str = "data/bm25_index"):
        # 使用 rank_bm25 库
        # 支持持久化存储

    def add_documents(self, texts: List[str], doc_ids: List[str]):
        """添加文档到索引"""

    def search(self, query: str, top_k: int = 8) -> List[dict]:
        """
        返回: [{'content': ..., 'doc_id': ..., 'score': ...}]
        """
```

#### 向量存储 (storage/vector_store.py)

```python
class VectorStore:
    """ChromaDB 向量数据库 + BM25 混合存储"""

    def __init__(self, persist_directory: str = "data/chroma_db"):
        self.client = chromadb.Client(...)
        self.embedding_model = EmbeddingModel()
        self.bm25_indexer = BM25Indexer(...)  # BM25 索引

    def add_documents(self, texts, metadatas, collection_name="documents"):
        """添加文档（同步到向量库和 BM25 索引）"""

    def search(self, query: str, top_k: int = 8) -> List[dict]:
        """Dense 向量检索"""

    def search_bm25(self, query: str, top_k: int = 8) -> List[dict]:
        """Sparse BM25 检索"""

    def delete_collection(self):
        """清空知识库（包括向量库和 BM25）"""
```

### 5.4 检索模块 (retrieval/)

#### 查询重写 (retrieval/query_rewrite.py)

```python
class QueryRewrite:
    """将单个查询改写为多个变体"""

    def rewrite(self, query: str) -> List[str]:
        """
        使用 LLM 生成查询变体，提升检索召回率

        输入: "Redbook 是什么"
        输出: ["Redbook 是什么", "Redbook 项目介绍", "Redbook 功能说明"]
        """
```

#### 混合检索 + RRF (retrieval/multi_retriever.py)

```python
class MultiRetriever:
    """混合检索：Dense + Sparse + RRF 融合"""

    def retrieve(self, queries: List[str], top_k: int = 8) -> List[dict]:
        """
        1. 对每个查询变体执行 Dense 和 Sparse 检索
        2. 使用 RRF 公式融合所有结果
        3. 返回去重合并后的候选文档

        RRF 公式: score[doc] += Σ 1 / (k + rank_i)
        k = 60 (rag_config.RRF_K)
        """
```

#### 粗排 (retrieval/coarse_ranker.py)

```python
class CoarseRanker:
    """使用 Reranker 模型进行初步排序"""

    def rank(self, query: str, candidates: List[dict], top_k: int = 8):
        """
        对候选文档打分，返回 top_k 个
        使用 bge-reranker-base 计算 query-document 相关性
        """
        # 返回: [(doc, score), ...] 按 score 降序
```

#### 精排 - 批量 Listwise (retrieval/fine_ranker.py)

```python
class FineRanker:
    """批量 Listwise 排序：N 次调用 → 1 次调用"""

    def rank(self, query: str, documents: List[dict]) -> List[dict]:
        """
        批量评估文档相关性：
        1. 将所有文档（最多8个）截断至600字符
        2. 组装 Listwise prompt，一次 LLM 调用获取排序
        3. 解析编号获取最终顺序
        4. 按排名赋予分数（rank1=3分, rank2=2.5分, ...）

        执行模型: qwen2.5:1.5b-instruct-q4_K_M (SMALL_MODEL)

        返回: [{content, relevance_score, has_answer, reasoning, ...}]
        """
```

#### 补充检索 (retrieval/supplement.py)

```python
class SupplementRetriever:
    """判断是否需要补充检索"""

    def should_retrieve(self, results: List[dict]) -> bool:
        """
        判断逻辑：
        - 有答案(has_answer=Y)且相关文档≥2 → 不补充
        - 相关文档<2 → 补充
        - 其他情况 → 补充
        """

    def expand_query(self, query: str, results: List[dict]) -> str:
        """
        基于低相关性结果生成扩展查询
        """
```

#### HyDE 伪文档 (retrieval/hyde.py)

```python
class HyDE:
    """HyDE (Hypothetical Document Embeddings)"""

    def classify_query_type(self, query: str) -> str:
        """
        判断问题是推理类还是事实类
        返回: 'reasoning' 或 'factual'
        """

    def generate_hypothetical_doc(self, query: str) -> str:
        """
        生成假想文档，用于检索扩展
        """
```

### 5.5 生成模块 (generation/)

#### 回答生成 (generation/answer_gen.py)

```python
class AnswerGenerator:
    """基于相关文档生成回答"""

    def generate(self, query: str, relevant_docs: List[dict]) -> str:
        """
        使用 qwen2.5:3b 生成回答

        Prompt 模板:
        "你是一个知识库问答助手。请根据以下参考文档回答用户问题。
        要求：
        1. 只基于提供的文档回答，不要编造信息
        2. 在回答中用 [n] 格式标注参考来源
        3. 如果文档中没有相关信息，请说明"
        """
```

### 5.6 RAG 流程整合 (main.py)

```python
class RAGPipeline:
    """完整 RAG 流程"""

    def index_document(self, file_path: str) -> Dict:
        """文档索引流程"""
        # 1. 加载文档
        # 2. 增强分块（保留 pre_context, heading）
        # 3. 向量 + BM25 双重存储

    def query(self, question: str, use_hyde: bool = False) -> RAGResult:
        """问答流程"""
        # 1. HyDE 自动判断（可选）
        # 2. 查询重写（或使用 HyDE）
        # 3. 混合检索（Dense + Sparse + RRF）
        # 4. 粗排
        # 5. 精排（批量 Listwise）
        # 6. 补充检索（必要时）
        # 7. 生成回答
```

**完整流程图**：

```
用户提问
    │
    ▼
┌─────────────────┐
│  HyDE 自动判断   │ ◀── 推理类? → 触发 HyDE
│(classify_query) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   查询重写/HyDE  │ ◀── qwen2.5:1.5b
│  (QueryRewrite) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   混合检索       │ ◀── Dense(向量) + Sparse(BM25)
│   + RRF 融合    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    粗排         │ ◀── bge-reranker-base
│ (CoarseRanker) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    精排         │ ◀── qwen2.5:1.5b
│ (FineRanker)   │    批量 Listwise（一次调用）
│  评分+排序      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  补充检索决策    │
│(SupplementRet.) │
│  需要更多? ────▶ 是
│    │            │
│    │ 否         │
└────┼────────────┘
     │
     ▼
┌─────────────────┐
│   回答生成       │ ◀── qwen2.5:3b
│(AnswerGenerator) │
└────────┬────────┘
         │
         ▼
     回答 + 来源
```

---

## 六、Web UI 使用说明

### 界面布局

```
┌─────────────────────────────────────────────────────────────┐
│              LLMRAG - 文档问答系统                          │
├─────────────────┬───────────────────────────────────────────┤
│  知识库管理      │              问答交互                       │
│                 │                                           │
│  [上传文档]     │  输入问题: [________________]              │
│  [索引文档]     │                                           │
│  [清空知识库]   │  [提交问题]                               │
│                 │                                           │
│  对话历史       │  回答:                                    │
│  [刷新历史]     │  ┌───────────────────────────────────┐    │
│  [清除历史]     │  │                                   │    │
│                 │  │   基于文档生成的回答...             │    │
│                 │  │                                   │    │
│                 │  └───────────────────────────────────┘    │
│                 │                                           │
│                 │  参考来源:                                │
│                 │  ┌───────────────────────────────────┐    │
│                 │  │ 内容预览     │ 相关性评分          │    │
│                 │  ├─────────────┼─────────────        │    │
│                 │  │ ...         │ 3                  │    │
│                 │  └─────────────┴─────────────┘    │
└─────────────────┴───────────────────────────────────────────┘
```

### 使用流程

1. **上传文档**：点击"上传文档"选择文件（PDF/TXT/MD/DOCX）
2. **索引文档**：点击"索引文档"将文档加入知识库
3. **等待状态**：显示"成功索引 X 个文本块"表示完成
4. **输入问题**：在输入框中输入问题
5. **提交查询**：点击"提交问题"或按回车
6. **查看结果**：查看生成的回答和相关文档来源

---

## 七、配置说明

### 7.1 模型配置 (config/model_config.py)

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| OLLAMA_BASE_URL | Ollama 服务地址 | http://localhost:11434 |
| SMALL_MODEL | 小模型（查询重写/精排） | qwen2.5:1.5b-instruct-q4_K_M |
| LARGE_MODEL | 大模型（回答生成） | qwen2.5:3b |
| EMBEDDING_MODEL | Embedding 模型 | bge-large-zh-v1.5 |
| RERANKER_MODEL | Reranker 模型 | bge-reranker-base |

### 7.2 RAG 参数 (config/rag_config.py)

| 配置项 | 说明 | 默认值 | 建议 |
|--------|------|--------|------|
| CHUNK_SIZE | 文本块大小 | 500 | 300-800 |
| CHUNK_OVERLAP | 块重叠 | 50 | chunk_size 的 10% |
| TOP_K_RETRIEVAL | 每路检索数 | 8 | 5-20 |
| NUM_QUERY_VARIANTS | 查询变体数 | 2 | 2-5 |
| RRF_K | RRF 融合参数 | 60 | 通常 60 |
| COARSE_TOP_K | 粗排保留数 | 8 | 5-20 |
| FINE_TOP_K | 精排保留数 | 8 | 5-20 |
| MIN_RELEVANCE_SCORE | 相关性阈值 | 1 | 1-2 |
| AUTO_HYDE_ENABLED | 自动 HyDE 触发 | True | 推理类问题自动使用 |

### 7.3 本地模型路径

如使用本地缓存模型，可在 `models/embedding.py` 和 `models/reranker.py` 中修改：

```python
# models/embedding.py
LOCAL_MODEL_PATH = "C:/Users/LWB/.cache/BAAI/bge-large-zh-v1___5"

# models/reranker.py
LOCAL_RERANKER_PATH = "C:/Users/LWB/.cache/BAAI/bge-reranker-base"
```

---

## 八、安装与运行

### 8.1 环境要求

- Python 3.10+
- Ollama 已安装并运行
- 至少 8GB 内存（推荐 16GB+）

### 8.2 安装步骤

```bash
# 1. 克隆/下载项目
cd LLMRAG

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动 Ollama
ollama serve

# 4. 拉取所需模型（首次）
ollama pull qwen2.5:1.5b-instruct-q4_K_M
ollama pull qwen2.5:3b

# 5. Embedding 和 Reranker 模型会自动下载
# 如需手动下载（使用阿里云镜像）：
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-reranker-base')"
```

### 8.3 启动服务

```bash
python main.py
```

访问 http://localhost:7860

---

## 九、API 参考

### 9.1 RAGPipeline

```python
from main import RAGPipeline

rag = RAGPipeline()

# 索引文档
result = rag.index_document("path/to/document.pdf")
# 返回: {"success": True, "message": "成功索引 59 个文本块", "chunk_count": 59}

# 问答
result = rag.query("Redbook 是什么项目？")
# 返回: RAGResult(answer="...", sources=[...], queries_used=[...])

# 清空知识库
result = rag.clear_index()
# 返回: {"success": True, "message": "知识库已清空"}
```

### 9.2 VectorStore

```python
from storage.vector_store import VectorStore

vs = VectorStore()

# 添加文档（自动同步到向量库和 BM25）
vs.add_documents(
    texts=["文本块1", "文本块2"],
    metadatas=[{"source": "doc1.md", "chunk_id": 0}, ...]
)

# Dense 向量检索
results = vs.search("查询文本", top_k=5)

# Sparse BM25 检索
results = vs.search_bm25("关键词查询", top_k=5)

# 删除
vs.delete_collection()
```

---

## 十、依赖包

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
pytest>=7.0.0
```

---

## 十一、扩展与定制

### 11.1 添加新的文档格式

在 `storage/document_loader.py` 中扩展 `DocumentLoader` 类：

```python
def _load_docx(self, file_path: str) -> str:
    """加载 DOCX 文件"""
    from docx import Document
    doc = Document(file_path)
    return "\n".join([p.text for p in doc.paragraphs])

def _load_new_format(self, file_path: str) -> str:
    """加载新格式"""
    # 实现你的解析逻辑
    pass
```

### 11.2 自定义分块策略

在 `storage/text_splitter.py` 中修改 `EnhancedTextSplitter.split_text` 方法。

### 11.3 修改检索流程

在 `main.py` 中调整 `RAGPipeline.query` 方法的调用顺序或参数。

---

## 十二、常见问题

### Q: 检索结果不理想？

- 调整 `CHUNK_SIZE`（减小到 300）
- 降低 `MIN_RELEVANCE_SCORE` 到 1
- 增加 `TOP_K_RETRIEVAL`
- 检查是否正确启用了混合检索

### Q: 回答不准确？

- 检查精排结果的 `has_answer` 字段
- 确认 `MIN_RELEVANCE_SCORE` 设置适当
- 增加精排候选数量 `COARSE_TOP_K`

### Q: 模型加载失败？

- 确认 Ollama 服务运行中：`ollama serve`
- 检查模型名称是否正确：`ollama list`
- 本地模型路径是否正确配置

### Q: HyDE 没有触发？

- 确认 `AUTO_HYDE_ENABLED = True` 在 `rag_config.py` 中
- 检查日志中是否有 "Auto HyDE triggered" 信息
- 问题可能是事实类而非推理类

---

## 十三、性能优化记录

| 优化项 | 优化前 | 优化后 | 提升 |
|--------|--------|--------|------|
| 精排调用 | N 次 API 调用 | 1 次批量调用 | ~96% 时间节省 |
| 检索召回 | 纯向量 Dense | Dense + Sparse + RRF | 关键词匹配提升 |
| 分块语义 | 纯大小切分 | 上下文窗口 + 语义保持 | 跨块连续性 |
| HyDE 使用 | 手动指定 | 自动判断触发 | 按需使用，不拖慢事实类 |

---

## 十四、License

MIT License

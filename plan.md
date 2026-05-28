# 本地 RAG 知识库实现计划

## 一、项目概述

基于 Architecture.md 架构设计，实现一个本地 RAG（检索增强生成）知识库系统，支持文档上传、语义搜索和智能问答。

---

## 二、技术栈

| 组件 | 技术选型 |
|------|----------|
| 编程语言 | Python 3.10+ |
| LLM 推理 | Ollama API (qwen2:1.5b, qwen2:7b) |
| 向量数据库 | ChromaDB |
| Embedding 模型 | bge-m3 (本地) |
| Reranker 模型 | bge-reranker-base (本地) |
| Web UI | Gradio |
| 框架 | LangChain / LangChain-Chatchat |

---

## 三、项目结构

```
LLMRAG/
├── config/
│   ├── __init__.py
│   ├── model_config.py      # 模型配置
│   └── rag_config.py        # RAG 参数配置
├── models/
│   ├── __init__.py
│   ├── embedding.py         # Embedding 模型封装
│   ├── reranker.py          # Reranker 模型封装
│   └── llm.py               # LLM 调用封装
├── storage/
│   ├── __init__.py
│   ├── document_loader.py   # 文档加载器
│   ├── text_splitter.py     # 文本分块
│   └── vector_store.py      # ChromaDB 存储
├── retrieval/
│   ├── __init__.py
│   ├── query_rewrite.py     # ① 查询重写
│   ├── hyde.py              # ② HyDE 伪文档 (可选)
│   ├── multi_retriever.py   # ③ 多路检索 + RRF 融合
│   ├── coarse_ranker.py     # ④ 粗排
│   ├── fine_ranker.py       # ⑤ 精排 + 信息标记
│   └── supplement.py        # ⑥ 补充检索决策
├── generation/
│   ├── __init__.py
│   └── answer_gen.py        # ⑦ 回答生成
├── ui/
│   ├── __init__.py
│   └── web_ui.py            # Gradio Web UI
├── utils/
│   ├── __init__.py
│   └── helpers.py           # 工具函数
├── logs/
│   └── .gitkeep
├── data/
│   ├── docs/                # 上传文档目录
│   └── chroma_db/          # ChromaDB 数据目录
├── tests/
│   └── test_*.py
├── main.py                  # 主入口
├── requirements.txt
└── README.md
```

---

## 四、核心模块实现

### 4.1 配置模块 (config/)

#### model_config.py
- `OLLAMA_BASE_URL`: Ollama 服务地址
- `SMALL_MODEL`: qwen2:1.5b（用于查询重写、精排）
- `LARGE_MODEL`: qwen2:7b（用于回答生成）
- `EMBEDDING_MODEL`: bge-m3
- `RERANKER_MODEL`: bge-reranker-base

#### rag_config.py
- `CHUNK_SIZE`: 500 字符
- `CHUNK_OVERLAP`: 50 字符
- `TOP_K_RETRIEVAL`: 8（每路检索返回数）
- `NUM_QUERY_VARIANTS`: 2（查询变体数量）
- `RRF_K`: 60（RRF 融合参数）
- `COARSE_TOP_K`: 8（粗排后保留数）
- `FINE_TOP_K`: 8（精排后保留数）
- `MIN_RELEVANCE_SCORE`: 2（最终回答采用的相关性阈值）

---

### 4.2 模型模块 (models/)

#### embedding.py
- 实现 `EmbeddingModel` 类
- 封装 bge-m3 模型加载与调用
- 提供 `encode(texts)` 方法

#### reranker.py
- 实现 `RerankerModel` 类
- 封装 bge-reranker-base 模型
- 提供 `rerank(query, documents)` 方法，返回相关性分数

#### llm.py
- 实现 `LLMClient` 类
- 封装 Ollama API 调用
- 提供 `generate(prompt, model)` 方法
- 支持流式输出

---

### 4.3 存储模块 (storage/)

#### document_loader.py
- 支持格式：PDF、TXT、Markdown、DOCX
- 实现 `DocumentLoader` 类
- `load(file_path)` → List[Document]

#### text_splitter.py
- 基于字符长度分块
- 实现 `TextSplitter` 类
- `split_text(text)` → List[str]
- 支持重叠 `overlap` 参数

#### vector_store.py
- 实现 `VectorStore` 类
- 封装 ChromaDB 客户端
- `add_documents(documents, embeddings)`
- `search(query_embedding, top_k)` → List[Document]
- `delete_collection()`

---

### 4.4 检索模块 (retrieval/)

#### query_rewrite.py
- 实现 `QueryRewrite` 类
- `rewrite(query)` → List[str]
- 使用 qwen2:1.5b 生成指定数量的查询变体
- Prompt 模板："
请将这个问题改写成 {n} 个不同的表达方式，保持语义一致：
原问题：{query}
改写："

#### hyde.py
- 实现 `HyDE` 类（可选功能）
- `generate_hypothetical_doc(query)` → str
- 使用小模型或大模型生成伪文档

#### multi_retriever.py
- 实现 `MultiRetriever` 类
- `retrieve(queries, top_k)` → List[Document]
- 并行执行多路检索
- 实现 RRF（Reciprocal Rank Fusion）融合去重
- RRF 公式：`score += 1 / (k + rank)`，k=60

#### coarse_ranker.py
- 实现 `CoarseRanker` 类
- `rank(query, candidates)` → List[Tuple[Document, score]]
- 使用 bge-reranker-base 打分
- 返回 top-8

#### fine_ranker.py
- 实现 `FineRanker` 类
- `rank(query, documents)` → List[Dict]
- 使用 qwen2:1.5b 对每个块输出：
  - 相关性评分：3（高）、2（中）、1（低）、0（不相关）
  - 是否含答案：Y / N
- Prompt 模板："
你是一个信息抽取模型。请评估以下文档块与问题的相关性。

问题：{query}

文档块：{chunk}

请输出：
相关性评分：3/2/1/0
是否含答案：Y/N
"

#### supplement.py
- 实现 `SupplementRetriever` 类
- `should_retrieve(results)` → bool
- 判断逻辑：若没有任何块标记"含答案Y"，则触发补充检索
- `expand_query(original_query)` → 新查询

---

### 4.5 生成模块 (generation/)

#### answer_gen.py
- 实现 `AnswerGenerator` 类
- `generate(query, relevant_docs)` → str
- 使用 qwen2:7b 生成回答
- 整合相关性≥2的文档块
- 在回答中添加脚注引用（如 [1], [2]）
- Prompt 模板："
你是一个知识库问答助手。请根据以下参考文档回答用户问题。
要求：
1. 只基于提供的文档回答，不要编造信息
2. 在回答中用 [n] 格式标注参考来源
3. 如果文档中没有相关信息，请说明"根据现有资料无法回答"

参考文档：
{docs}

用户问题：{query}

回答："

---

### 4.6 UI 模块 (ui/)

#### web_ui.py
- 使用 Gradio 构建
- 页面布局：
  - 左侧：文档上传区 + 知识库管理
  - 右侧：问答交互区
- 功能：
  - `upload_file()`: 上传文档并入库
  - `chat(query)`: 问答交互
  - `show_history()`: 展示对话历史
  - `clear_knowledge_base()`: 清空知识库

---

## 五、实现步骤

### 阶段一：基础框架搭建

| 步骤 | 任务 | 优先级 |
|------|------|--------|
| 1.1 | 创建项目结构，初始化 Git | P0 |
| 1.2 | 编写配置文件 (config/) | P0 |
| 1.3 | 实现 LLM、Embedding、Reranker 模型封装 | P0 |
| 1.4 | 实现 ChromaDB 存储模块 | P0 |
| 1.5 | 编写 requirements.txt | P0 |

### 阶段二：核心检索流程

| 步骤 | 任务 | 优先级 |
|------|------|--------|
| 2.1 | 实现查询重写模块 | P0 |
| 2.2 | 实现多路检索 + RRF 融合 | P0 |
| 2.3 | 实现粗排模块 | P0 |
| 2.4 | 实现精排 + 信息标记模块 | P0 |
| 2.5 | 实现补充检索决策模块 | P1 |
| 2.6 | 实现 HyDE 模块（可选） | P2 |

### 阶段三：生成与 UI

| 步骤 | 任务 | 优先级 |
|------|------|--------|
| 3.1 | 实现回答生成模块 | P0 |
| 3.2 | 实现 Web UI | P0 |
| 3.3 | 串联完整 RAG 流程 | P0 |

### 阶段四：测试与优化

| 步骤 | 任务 | 优先级 |
|------|------|--------|
| 4.1 | 单元测试编写 | P1 |
| 4.2 | 端到端测试 | P1 |
| 4.3 | 性能优化（缓存、批处理） | P2 |
| 4.4 | 错误处理与日志完善 | P1 |

---

## 六、API 设计

### 6.1 内部 API

```python
# 文档入库
vector_store.add_documents(documents: List[Document], embeddings: np.ndarray)

# 检索流程
query_rewrite.rewrite(query: str) -> List[str]
multi_retriever.retrieve(queries: List[str], top_k: int) -> List[Document]
coarse_ranker.rank(query: str, candidates: List[Document]) -> List[Tuple[Document, float]]
fine_ranker.rank(query: str, documents: List[Document]) -> List[Dict]
supplement.should_retrieve(fine_results: List[Dict]) -> bool

# 生成流程
answer_gen.generate(query: str, relevant_docs: List[Document]) -> str
```

### 6.2 Web UI 接口

| 接口 | 方法 | 功能 |
|------|------|------|
| `/upload` | POST | 上传文档到知识库 |
| `/chat` | POST | 问答交互 |
| `/clear` | POST | 清空知识库 |
| `/status` | GET | 检查模型状态 |

---

## 七、依赖包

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
```

---

## 八、部署说明

### 8.1 环境准备

1. 安装 Ollama 并拉取模型：
   ```bash
   ollama pull qwen2:1.5b
   ollama pull qwen2:7b
   ```

2. 安装 Embedding 和 Reranker 模型（首次使用时自动下载）

### 8.2 启动服务

```bash
# 启动 Ollama 服务
ollama serve

# 安装依赖
pip install -r requirements.txt

# 运行主程序
python main.py
```

### 8.3 访问 UI

打开浏览器访问 `http://localhost:7860`

---

## 九、验收标准

1. ✅ 支持上传 PDF、TXT、Markdown 文档
2. ✅ 文档成功入库并建立向量索引
3. ✅ 查询重写能生成多个查询变体
4. ✅ 多路检索 + RRF 融合正常工作
5. ✅ 粗排和精排模块输出正确
6. ✅ 补充检索决策逻辑正确
7. ✅ 回答生成包含脚注引用
8. ✅ Web UI 可正常使用
9. ✅ 端到端流程测试通过

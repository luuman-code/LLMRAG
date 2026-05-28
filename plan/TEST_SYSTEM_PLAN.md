# RAG 自动化测试系统实现计划

## 一、系统概述

### 1.1 目标
实现**全自动化的 RAG 测试系统**，由 LLM 根据测试文档自动生成测试集，并生成详细报告供强模型分析当前 RAG 知识库的优化方向。

### 1.2 核心流程
```
用户上传测试文档
    ↓
LLM 生成测试集（基于文档 + RAG机制说明）
    ↓
自动化运行测试 → 收集结果（回答、来源、耗时）
    ↓
LLM 评分（本地/云端可选）
    ↓
生成详细分析报告 → 供强模型分析优化方向
```

---

## 二、测试集生成

### 2.1 测试集命名规则
- **文件命名**：使用源文档名称，如 `数据结构课程设计要求与选题_test_set.json`
- **存放路径**：`testRAG/datasets/{文档名}_test_set.json`

### 2.2 LLM 生成原则

```
测试集生成标准
├── 1. 覆盖完整性
│   ├── 覆盖 RAG 流程各阶段：查询改写 → 检索 → 粗排 → 精排 → 生成
│   ├── 覆盖不同文件类型：.docx, .pdf, .md, .txt, .py 等
│   └── 覆盖不同难度：easy, medium, hard
│
├── 2. 问题设计原则
│   ├── 事实型问题 - 直接检索即可回答
│   ├── 理解型问题 - 需要理解后整合
│   ├── 分析型问题 - 需要多文档关联
│   ├── 推理型问题 - 需要 HyDE 增强检索
│   └── 评价型问题 - 需要综合判断
│
└── 3. 难度分布
    ├── easy: 40%
    ├── medium: 40%
    └── hard: 20%
```

### 2.3 发送给 LLM 的上下文

```json
{
  "instructions": "你是一个 RAG 测试集生成专家...",
  "rag_system_info": {
    "name": "LLMRAG",
    "version": "1.0",
    "流程": "查询改写 → 多路检索(Dense+Sparse+RRF) → 粗排(Reranker) → 精排(Listwise) → 补充检索 → 生成答案",
    "模块": {
      "query_rewrite": "将单查询扩展为多个变体，提升召回",
      "multi_retriever": "Dense向量检索 + Sparse BM25检索，RRF融合",
      "coarse_ranker": "使用bge-reranker-base进行重排",
      "fine_ranker": "使用qwen2.5:1.5b进行批量Listwise排序",
      "supplement": "判断是否需要补充检索",
      "hyde": "推理类问题自动触发HyDE生成假想文档",
      "answer_gen": "使用qwen2.5:3b生成最终答案"
    },
    "配置参数": {
      "CHUNK_SIZE": 500,
      "TOP_K_RETRIEVAL": 8,
      "FINE_TOP_K": 8,
      "RRF_K": 60,
      "AUTO_HYDE_ENABLED": True
    },
    "分块策略": {
      ".docx": "WordChunkingStrategy - 按段落/样式切分",
      ".pdf": "PDFChunkingStrategy - 布局感知切分",
      ".md": "MarkdownChunkingStrategy - 按标题结构切分",
      ".py": "CodeChunkingStrategy - 按AST/函数边界切分",
      "default": "GeneralTextChunkingStrategy - 按句子切分"
    }
  },
  "测试文档": {
    "filename": "xxx.docx",
    "file_type": ".docx",
    "content": "文档内容..."
  },
  "输出格式要求": {
    "格式": "JSON",
    "question_count": "15-30题",
    "difficulty_distribution": "easy:40%, medium:40%, hard:20%"
  }
}
```

### 2.4 测试集输出格式

```json
{
  "metadata": {
    "source_document": "文件名",
    "file_type": ".docx",
    "dataset_name": "文件名_test_set",
    "total_questions": 20,
    "generated_by": "LLM",
    "generation_time": "ISO时间"
  },
  "questions": [
    {
      "id": 1,
      "category": "basic_info|topic_related|comprehensive|advanced",
      "difficulty": "easy|medium|hard",
      "question_type": "factual|comprehension|analysis|reasoning|evaluation",
      "rag_stage": "retrieval|ranking|generation",
      "question": "问题内容",
      "expected_answer": "期望的答案要点",
      "key_points": ["关键点1", "关键点2"],
      "test_rag_aspects": ["分块策略", "检索", "精排"]
    }
  ]
}
```

---

## 三、评分器设计

### 3.1 双模式评分器

| 模式 | LLM选择 | 调用方式 | 每次处理问题数 | 说明 |
|------|---------|----------|---------------|------|
| **本地LLM** | qwen2.5:3b (默认) | 多次调用 | 5个/批 | 串行多批次，每批并行打分，避免上下文溢出 |
| **云端LLM** | 用户配置 | 单次调用 | 全部 | 单次处理所有问题，利用大上下文并行打分 |

### 3.2 默认评分指标（满分10分，可自定义）

| 指标ID | 指标名称 | 说明 |
|--------|----------|------|
| `relevance` | 查询准确率 | 回答与问题相关程度 |
| `efficiency` | 效率 | 时间消耗是否合理 |
| `answer_quality` | 回答质量 | 内容有效且完整 |
| `retrieval_quality` | 检索质量 | 参考来源相关性 |

### 3.3 评分 Prompt

**本地 LLM（批次处理，每批5个问题）：**
```
你是一个 RAG 系统评分专家。请对以下 5 道问题进行评分。

问题列表：
1. [问题1]
2. [问题2]
3. [问题3]
4. [问题4]
5. [问题5]

RAG 回答列表：
1. [回答1]
2. [回答2]
3. [回答3]
4. [回答4]
5. [回答5]

期望答案要点：
1. [要点1]
2. [要点2]
...

评分指标（每项10分）：
- relevance: 查询准确率
- efficiency: 效率（根据耗时判断）
- answer_quality: 回答质量（完整性准确性）
- retrieval_quality: 检索质量（来源相关性）

请输出 JSON 格式：
{
  "1": {"relevance": X, "efficiency": X, "answer_quality": X, "retrieval_quality": X},
  "2": {...},
  ...
}
```

**云端 LLM（一次性处理全部问题）：**
```
你是一个 RAG 系统评分专家。请对以下所有问题进行并行评分。

[包含全部问题和回答的完整上下文]

评分指标（每项10分）：
- relevance: 查询准确率
- efficiency: 效率
- answer_quality: 回答质量
- retrieval_quality: 检索质量

输出所有问题的评分结果...
```

### 3.4 用户配置参数

```python
# 本地LLM配置（默认）
LOCAL_LLM_CONFIG = {
    "mode": "local",
    "provider": "ollama",
    "base_url": "http://localhost:11434",
    "model": "qwen2.5:3b",
    "batch_size": 5,
    "max_tokens": 2048,
    "temperature": 0.1
}

# 云端LLM配置（需用户填写）
CLOUD_LLM_CONFIG = {
    "mode": "cloud",
    "provider": "openai",  # 或 anthropic/gemini 等
    "base_url": "",         # 用户填写
    "api_key": "",           # 用户填写
    "model": "",             # 用户填写，如 "gpt-4o"
    "max_tokens": 4096,
    "temperature": 0.1
}
```

---

## 四、文件类型追踪

### 4.1 追踪内容
每次测试需要记录：
- 测试的文件列表及类型
- 每个文件类型的分块策略配置
- 报告按文件类型分类汇总

### 4.2 测试元数据格式

```json
{
  "test_time": "2026-05-08T12:00:00",
  "documents": [
    {
      "filename": "数据结构课程设计要求与选题.docx",
      "file_type": ".docx",
      "chunk_strategy": "WordChunkingStrategy",
      "chunk_size": 500,
      "total_chunks": 128
    }
  ]
}
```

---

## 五、报告生成设计

**报告生成器不调用 LLM**，直接组装已有数据（测试集、测试结果、评分、元数据）拼装为 Markdown 格式报告。

### 5.1 组装数据来源

| 数据来源 | 说明 |
|----------|------|
| `test_metadata.json` | 测试时间、文档列表、文件类型、分块策略配置 |
| `{文档名}_test_set.json` | 测试问题、期望答案、类别、难度分布 |
| `{文档名}_test_results.json` | RAG 回答、来源、耗时指标 |
| `scores.json` | 评分结果（relevance、efficiency、answer_quality、retrieval_quality） |

### 5.2 报告结构

```
testRAG/
├── datasets/                              # LLM 生成的测试集
│   └── {文档名}_test_set.json
├── results/                              # 测试结果
│   └── {文档名}_test_results.json
├── scores/                               # 评分结果
│   └── {文档名}_scores.json
├── reports/                              # 分析报告（拼装生成）
│   └── {文档名}_report.md
└── test_metadata.json                    # 测试元数据
```

### 5.3 报告内容模板

```markdown
# RAG 知识库测试分析报告

## 一、测试概览
- 测试时间：{test_time}
- 测试文档：{filename} ({file_type})
- 分块策略：{chunk_strategy} (chunk_size={chunk_size})
- 总题数：{total_questions}

## 二、评分配置
- 评分指标：relevance、efficiency、answer_quality、retrieval_quality
- 评分模式：{local/cloud LLM}

## 三、整体性能分析

### 3.1 按指标统计
| 指标 | 平均分 | 最高分 | 最低分 |
|------|--------|--------|--------|
| relevance | X.X | X.X | X.X |
| efficiency | X.X | X.X | X.X |
| answer_quality | X.X | X.X | X.X |
| retrieval_quality | X.X | X.X | X.X |

### 3.2 性能耗时分析
| 阶段 | 平均耗时(ms) | 最大耗时(ms) | 最小耗时(ms) |
|------|-------------|-------------|-------------|
| query_rewrite | XXX | XXX | XXX |
| multi_retrieve | XXX | XXX | XXX |
| coarse_rank | XXX | XXX | XXX |
| fine_rank | XXX | XXX | XXX |
| supplement | XXX | XXX | XXX |
| answer_gen | XXX | XXX | XXX |
| **总计** | **XXX** | XXX | XXX |

### 3.3 按类别统计
| 类别 | 题数 | 平均分 | 得分率 |
|------|------|--------|--------|
| basic_info | X | X.X | XX% |
| topic_related | X | X.X | XX% |
| difficulty_selection | X | X.X | XX% |
| test_data | X | X.X | XX% |
| comprehensive | X | X.X | XX% |
| advanced | X | X.X | XX% |

### 3.4 按难度统计
| 难度 | 题数 | 平均分 | 得分率 |
|------|------|--------|--------|
| easy | X | X.X | XX% |
| medium | X | X.X | XX% |
| hard | X | X.X | XX% |

## 四、按文件类型分析

### {file_type} 文档 ({chunk_strategy})
- 测试题数：{questions_count}
- 平均分：{avg_score}
- 主要问题：{main_issues}

## 五、详细测试结果

### 5.1 优秀表现案例 (得分 >= 8/10)
| 题号 | 问题 | 得分 | 关键点 |
|------|------|------|--------|
| X | ... | X.X | ... |

### 5.2 需改进案例 (得分 < 6/10)
| 题号 | 问题 | 得分 | 问题分析 |
|------|------|------|----------|
| X | ... | X.X | ... |

## 六、结论
- 整体得分率：XX%
- 主要优化方向：...
```

---

## 六、系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        测试系统架构                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. 文档上传                                                     │
│     └── 用户上传测试文档                                          │
│     └── 文档名作为测试集文件名                                    │
│                                                                  │
│  2. 测试集生成                                                   │
│     ├── 调用 LLM (qwen2.5:3b) 生成测试集                        │
│     ├── 保存到 testRAG/datasets/{文档名}_test_set.json            │
│     └── 生成元数据文件                                            │
│                                                                  │
│  3. 自动化测试                                                   │
│     ├── 加载测试集                                               │
│     ├── 遍历问题调用 RAG                                         │
│     ├── 收集 answer + sources + metrics                          │
│     └── LLM 评分（本地/云端可选）                                │
│                                                                  │
│  4. 报告生成（不调用 LLM，直接拼装数据）                         │
│     ├── 读取 test_metadata.json                                  │
│     ├── 读取 {文档名}_test_results.json                          │
│     ├── 读取 {文档名}_scores.json                                │
│     ├── 按模板拼装 Markdown 报告                                  │
│     └── 保存到 testRAG/reports/{文档名}_report.md                 │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 七、需创建的文件

### 1. `tests/test_dataset_generator.py` - 测试集生成器

**核心功能：**
- 读取上传的测试文档
- 组装 prompt（文档内容 + RAG机制说明）
- 调用 LLM 生成测试集
- 使用源文档名命名测试集文件
- 保存到 `testRAG/datasets/`

**主要类：**
```python
class TestDatasetGenerator:
    def __init__(self, llm_client):
        self.llm = llm_client

    def generate(self, document_path: str, rag_info: dict, num_questions: int = 20) -> dict:
        """生成测试集"""
```

### 2. `tests/auto_scorer.py` - 双模式评分器

**核心功能：**
- 支持本地/云端 LLM 评分
- 本地模式：分批处理（每批5个问题）
- 云端模式：一次性处理全部问题
- 可配置的评分指标

**主要类：**
```python
class ConfigurableScorer:
    def __init__(self, scoring_config: dict = None, llm_config: dict = None):
        """初始化评分器"""

    def score(self, test_results: List[dict]) -> List[dict]:
        """评分入口，自动选择本地/云端模式"""

    def _score_local(self, test_results: List[dict]) -> List[dict]:
        """本地LLM评分 - 分批处理"""

    def _score_cloud(self, test_results: List[dict]) -> List[dict]:
        """云端LLM评分 - 一次性处理"""
```

### 3. `tests/auto_test_engine.py` - 自动化测试引擎

**核心功能：**
- 加载测试集
- 遍历每个问题调用 RAG
- 收集回答、来源、耗时指标
- 调用评分器进行评分
- 返回测试结果

**主要类：**
```python
class AutoTestEngine:
    def __init__(self, rag_system, scorer):
        """初始化测试引擎"""

    def run_full_test(self, test_dataset: dict) -> dict:
        """运行完整测试流程"""

    def _run_single_test(self, question: dict) -> dict:
        """运行单个测试"""

    def save_results(self, results: dict, output_dir: str):
        """保存测试结果"""
```

### 4. `tests/auto_report_generator.py` - 报告生成器

**核心功能：**
- **不调用 LLM**，直接组装已有数据拼装 Markdown 报告
- 从 `test_metadata.json` 获取测试元数据
- 从 `{文档名}_test_results.json` 获取测试结果和耗时指标
- 从 `{文档名}_scores.json` 获取评分结果
- 按文件类型、难度、类别分类汇总
- 保存到 `testRAG/reports/`

**主要类：**
```python
class AutoReportGenerator:
    def __init__(self):
        """初始化报告生成器"""

    def generate(self, metadata_path: str, results_path: str, scores_path: str, output_path: str) -> str:
        """组装数据生成报告，返回报告文件路径"""

    def _build_report_header(self, metadata: dict) -> str:
        """组装报告头部：测试概览"""

    def _build_metrics_section(self, results: dict) -> str:
        """组装性能分析：耗时指标统计"""

    def _build_category_stats(self, scores: list) -> str:
        """组装按类别统计"""

    def _build_difficulty_stats(self, scores: list) -> str:
        """组装按难度统计"""

    def _build_excellent_cases(self, scores: list, results: list) -> str:
        """组装优秀案例 (得分 >= 8)"""

    def _build_poor_cases(self, scores: list, results: list) -> str:
        """组装需改进案例 (得分 < 6)"""

    def _build_conclusion(self, stats: dict) -> str:
        """组装结论"""
```

### 5. `tests/rag_info.py` - RAG 系统信息

**核心功能：**
- 提供 RAG 系统机制说明
- 供测试集生成器和评分器使用

**主要类：**
```python
def get_rag_system_info() -> dict:
    """返回 RAG 系统信息字典"""

RAG_SYSTEM_INFO = {
    "name": "LLMRAG",
    "流程": {...},
    "模块": {...},
    "分块策略": {...},
    "配置参数": {...}
}
```

---

## 八、Web UI 修改

### 新增 Tab：自动化测试

```
┌──────────────────────────────────────────────────────────────┐
│  [基础问答] [知识库管理] [自动化测试]                          │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  自动化测试                                                  │
│  ┌────────────────────────────────────────────────────┐   │
│  │ 1. 上传测试文档                                      │   │
│  │    [上传 .docx/.pdf/.md 文件]                        │   │
│  │    当前文档: 数据结构课程设计要求与选题.docx            │   │
│  │                                                       │   │
│  │ 2. 生成测试集                                          │   │
│  │    [基于文档 + RAG机制 自动生成测试集]                 │   │
│  │    状态: ✓ 已生成 → testRAG/datasets/xxx_test_set.json│   │
│  │                                                       │   │
│  │ 3. 评分器配置                                         │   │
│  │    ○ 本地LLM (qwen2.5:3b) [默认]                     │   │
│  │    ○ 云端LLM                                          │   │
│  │    [batch_size: 5]  [API配置...]                     │   │
│  │                                                       │   │
│  │ 4. 运行测试                                           │   │
│  │    [运行全部测试]                                      │   │
│  │    进度: ████████████░░░░ 12/20 (60%)               │   │
│  │                                                       │   │
│  │ 5. 报告                                               │   │
│  │    [生成详细报告]                                      │   │
│  └────────────────────────────────────────────────────┘   │
│                                                              │
│  测试概览                                                    │
│  ┌────────────────────────────────────────────────────┐   │
│  │ 测试文档: xxx.docx | 类型: .docx                     │   │
│  │ 总题数: 20 | 通过率: 85% | 平均分: 8.5/10           │   │
│  └────────────────────────────────────────────────────┘   │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 九、实施步骤

| 步骤 | 文件 | 说明 |
|------|------|------|
| 1 | `tests/rag_info.py` | RAG 系统信息配置 |
| 2 | `tests/test_dataset_generator.py` | 测试集生成器 |
| 3 | `tests/auto_scorer.py` | 双模式评分器 |
| 4 | `tests/auto_test_engine.py` | 测试引擎 |
| 5 | `tests/auto_report_generator.py` | 报告生成器 |
| 6 | `ui/web_ui.py` | 添加自动化测试 Tab |
| 7 | 测试验证 | 完整流程测试 |

---

## 十、验证方法

1. **启动 LLMRAG**：`python main.py`
2. **上传测试文档**：上传 .docx 文件
3. **生成测试集**：系统自动调用 LLM 生成
4. **运行自动化测试**：点击运行全部测试
5. **查看报告**：生成并查看详细分析报告
6. **核对结果**：验证报告内容的准确性

---

## 十一、目录结构

```
LLMRAG/
├── tests/
│   ├── test_dataset_generator.py    # 测试集生成器
│   ├── auto_scorer.py               # 双模式评分器
│   ├── auto_test_engine.py          # 测试引擎
│   ├── auto_report_generator.py     # 报告生成器（拼装式，无 LLM）
│   └── rag_info.py                  # RAG 系统信息
├── ui/
│   └── web_ui.py                   # Web UI（含自动化测试 Tab）
└── testRAG/                        # 测试输出目录
    ├── datasets/                    # 测试集
    ├── results/                    # 测试结果
    ├── scores/                     # 评分结果
    └── reports/                    # 分析报告（拼装生成）
```

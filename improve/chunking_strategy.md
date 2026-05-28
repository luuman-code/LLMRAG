# 分块策略文档 (Chunking Strategy)

## 概述

当前 RAG 系统采用**多策略文本分块系统**，支持根据文档类型智能选择分块策略。

---

## 一、架构设计

```
DocumentLoader (加载文档)
        ↓
Document (content + metadata)
        ↓
TextSplitter (智能策略选择)
        ↓
ChunkingStrategyRegistry (策略注册表)
        ↓
┌─────────────────────────────────────┐
│  BaseChunkingStrategy (基类)          │
├─────────────────────────────────────┤
│  GeneralTextChunkingStrategy (默认)   │ ✅
│  PDFChunkingStrategy                 │ ✅
│  CodeChunkingStrategy                │ ✅
│  MarkdownChunkingStrategy (预留)     │ 🔧
│  WordChunkingStrategy (预留)         │ 🔧
└─────────────────────────────────────┘
```

---

## 二、策略注册表 (ChunkingStrategyRegistry)

```python
class ChunkingStrategyRegistry:
    _strategies: Dict[str, type] = {}    # 策略名 -> 策略类
    _extensions: Dict[str, str] = {}      # 扩展名 -> 策略名

    @classmethod
    def register(cls, name: str, strategy_class: type, extensions: List[str])
    @classmethod
    def get_strategy(cls, doc_type: str) -> BaseChunkingStrategy
```

---

## 三、文档类型与策略映射

| 文档类型 | 文件扩展名 | 分块策略 |
|---------|-----------|---------|
| PDF | `.pdf` | `PDFChunkingStrategy` |
| 代码 | `.py`, `.js`, `.java`, `.cpp`, `.go`, `.rs` 等 | `CodeChunkingStrategy` |
| Markdown | `.md`, `.markdown` | `MarkdownChunkingStrategy` |
| Word | `.docx` | `WordChunkingStrategy` |
| 文本 | `.txt`, `.text`, `.log` | `GeneralTextChunkingStrategy` |

---

## 四、策略类设计

### 4.1 基类: BaseChunkingStrategy

```python
class BaseChunkingStrategy(ABC):
    @abstractmethod
    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]
```

返回 chunk 结构：
```python
{
    "content": str,      # 最终存入向量的文本（含必要的上下文字段拼接）
    "pre_context": str,  # 前一逻辑块的结尾句子（≤80字符）
    "heading": str,      # 当前块所属的章节/模块标题（用层级路径表示）
    "chunk_id": str,     # 唯一标识
    "chunk_type": str    # 块类型：paragraph | code_block | table | heading | list_item 等
}
```

### 4.2 默认策略: GeneralTextChunkingStrategy

适用：普通文本文档

特点：
- 句子级动态分块（不断句）
- Pre-context 保留
- Markdown 标题感知
- 表格保护

### 4.3 PDF 策略: PDFChunkingStrategy

适用：PDF 文档

**已实现功能：**
- ✅ 布局感知分块（PyMuPDF/fiz）
- ✅ 标题层级检测（字体大小 + 粗体）
- ✅ 段落重建（Y 坐标合并）
- ✅ 表格检测（多列布局识别）
- ✅ 页码上下文

**核心流程：**
```
1. 页面文本块提取 → 字体/坐标信息
2. 标题识别 → 字体聚类 + 粗体判断
3. 段落重建 → Y 坐标相近合并
4. 句子级分块 → 保持语义完整
5. 表格单独处理 → chunk_type="table"
```

**依赖库：** PyMuPDF (`pip install pymupdf`)

### 4.4 代码策略: CodeChunkingStrategy

适用：代码文件

**已实现功能：**
- ✅ AST 解析（tree-sitter）
- ✅ 函数/类/方法边界检测
- ✅ 代码块自动拆分（按内部逻辑块）
- ✅ 模块路径作为 heading
- ✅ Markdown 代码块包裹
- ✅ 回退到正则解析

**支持语言：** Python, JavaScript, TypeScript, Java, C++, Go, Rust 等

**依赖库：** tree-sitter, tree-sitter-languages (`pip install tree-sitter tree-sitter-languages`)

### 4.5 Markdown 策略: MarkdownChunkingStrategy (预留)

适用：Markdown 文档

预留功能：
- [ ] 标题层级结构感知
- [ ] 代码块保护
- [ ] 列表项完整性

### 4.6 Word 策略: WordChunkingStrategy (预留)

适用：Word 文档 (.docx)

预留功能：
- [ ] 样式感知（Heading 1/2/3）
- [ ] 段落结构保持
- [ ] 表格和列表保护

---

## 五、API 接口

### 5.1 TextSplitter.split_text()

```python
text_splitter = TextSplitter()

# 自动根据 metadata 选择策略
chunks = text_splitter.split_text(
    text="文档内容",
    metadata={"format": ".pdf", "source": "/path/to/file.pdf"}
)
```

### 5.2 TextSplitter.split_text_with_strategy()

```python
# 手动指定策略
chunks = text_splitter.split_text_with_strategy(
    text="文档内容",
    strategy_name="pdf",  # 'pdf', 'code', 'markdown', 'word', 'general'
    metadata={}
)
```

### 5.3 TextSplitter.list_available_strategies()

```python
strategies = TextSplitter.list_available_strategies()
# ['pdf', 'code', 'markdown', 'word', 'general']
```

---

## 六、代码位置

| 文件 | 描述 |
|------|------|
| `storage/text_splitter.py` | 多策略分块系统实现 |
| `ui/web_ui.py` | Web UI 调用（传递 metadata） |
| `main.py` | 主程序调用（传递 metadata） |

---

## 七、扩展新策略

```python
from storage.text_splitter import (
    BaseChunkingStrategy,
    ChunkingStrategyRegistry
)

class MyCustomStrategy(BaseChunkingStrategy):
    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        # 实现自定义分块逻辑
        ...

# 注册新策略
ChunkingStrategyRegistry.register(
    'my_custom',
    MyCustomStrategy,
    ['.myext']  # 支持的扩展名
)
```

---

## 八、实现状态

| 策略 | 状态 | chunk_type 输出 | 说明 |
|------|------|----------------|------|
| GeneralTextChunkingStrategy | ✅ 已实现 | `paragraph` | 通用文本分块 |
| PDFChunkingStrategy | ✅ 已实现 | `paragraph`/`table` | 布局感知分块 |
| CodeChunkingStrategy | ✅ 已实现 | `function`/`class` | AST + 语法边界分块 |
| MarkdownChunkingStrategy | 🔧 预留 | `markdown` | 待实现 |
| WordChunkingStrategy | 🔧 预留 | `word` | 待实现 |

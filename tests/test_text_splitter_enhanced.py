# tests/test_text_splitter_enhanced.py
"""
测试脚本：对比原始分块 vs 增强分块（上下文窗口 + 语义保持）
"""
import sys
import re
sys.path.insert(0, 'C:/Users/LWB/Desktop/LLMRAG')

from storage.text_splitter import TextSplitter
from typing import List, Dict


class EnhancedTextSplitter:
    """增强型文本分块器

    改进点：
    1. Sentence-based 动态分块（确保句子不被截断）
    2. Pre-context 前向上下文（保留跨块上下文）
    3. Markdown 标题全局上下文（嵌入时拼接标题信息）
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.sentence_endings = re.compile(r'[。！？；\n]+')
        self.table_pattern = re.compile(r'\|[^\n]+\|[^\n]*\n\|[-:\s|]+\|[^\n]*\n(?:\|[^\n]+\|[^\n]*\n)*')

    def split_text(self, text: str) -> List[Dict]:
        """分块并返回增强信息"""
        if not text or not text.strip():
            return []

        # 1. 保护表格
        tables = []
        protected_text = self._protect_tables(text, tables)

        # 2. 按行处理，追踪当前标题
        lines = protected_text.split('\n')
        segments = []  # (heading, content_lines)

        current_heading = ""
        current_lines = []

        for line in lines:
            stripped = line.strip()

            # 检测标题行
            heading_match = re.match(r'^(#{1,6})\s+([^\n]+)', stripped)
            if heading_match and not stripped.startswith('```'):
                # 保存之前的段落
                if current_lines:
                    segments.append((current_heading, '\n'.join(current_lines)))
                    current_lines = []
                current_heading = stripped
            else:
                current_lines.append(line)

        # 保存最后一段
        if current_lines:
            segments.append((current_heading, '\n'.join(current_lines)))

        # 3. 分块
        chunks = []
        prev_tail = ""

        for heading, content in segments:
            if not content.strip():
                continue

            # 如果内容超过chunk_size，按句子分割
            if len(content) > self.chunk_size:
                sentence_chunks = self._split_by_sentences(content)
                for sc in sentence_chunks:
                    if sc.strip():
                        chunks.append(self._make_chunk(sc, heading, prev_tail, tables))
                        prev_tail = self._extract_tail(sc)
            else:
                chunks.append(self._make_chunk(content, heading, prev_tail, tables))
                prev_tail = self._extract_tail(content)

        # 4. 恢复表格
        for chunk in chunks:
            chunk['content'] = self._restore_tables(chunk['content'], tables)
            chunk['pre_context'] = self._restore_tables(chunk['pre_context'], tables) if chunk['pre_context'] else ""

        # 5. 过滤空块并分配ID
        chunks = [c for c in chunks if c['content'].strip()]
        for i, chunk in enumerate(chunks):
            chunk['chunk_id'] = f"chunk_{i}"

        return chunks

    def _make_chunk(self, content: str, heading: str, pre_context: str, tables: List[str]) -> Dict:
        """创建块"""
        # 如果有标题且内容不包含标题，拼接到内容前面
        if heading and heading not in content[:100]:
            content = f"{heading}\n\n{content}"
        return {
            "content": content,
            "pre_context": pre_context,
            "heading": heading,
            "chunk_id": ""
        }

    def _extract_tail(self, text: str, max_chars: int = 80) -> str:
        """提取文本末尾的句子作为pre_context"""
        # 按句子分割
        parts = self.sentence_endings.split(text)
        sentences = [s.strip() for s in parts if s.strip()]

        if not sentences:
            return ""

        # 取最后1-2个句子
        tail = sentences[-1]
        if len(sentences) > 1:
            tail = sentences[-2] + sentences[-1]

        # 限制长度
        if len(tail) > max_chars:
            tail = tail[-max_chars:]

        return tail

    def _split_by_sentences(self, text: str) -> List[str]:
        """按句子分割长文本"""
        parts = self.sentence_endings.split(text)
        sentences = []

        for i in range(0, len(parts) - 1, 2):
            if parts[i].strip():
                sentences.append(parts[i] + parts[i + 1])
        if len(parts) % 2 == 1 and parts[-1].strip():
            sentences.append(parts[-1])

        # 合并到chunks
        chunks = []
        current = []
        current_size = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            sentence_size = len(sentence)

            if current_size + sentence_size > self.chunk_size and current:
                chunks.append(''.join(current))
                current = [sentence]
                current_size = sentence_size
            else:
                current.append(sentence)
                current_size += sentence_size

        if current:
            chunks.append(''.join(current))

        return [c for c in chunks if c.strip()]

    def _protect_tables(self, text: str, tables: List[str]) -> str:
        """保护表格"""
        def replace_table(match):
            tables.append(match.group(0))
            return f"__TABLE_{len(tables) - 1}__"
        return self.table_pattern.sub(replace_table, text)

    def _restore_tables(self, text: str, tables: List[str]) -> str:
        """恢复表格"""
        for i, table in enumerate(tables):
            text = text.replace(f"__TABLE_{i}__", table)
        return text


def test_with_technical_doc():
    """技术文档测试"""
    return """# RedBook 分布式文档数据库

## 项目简介

RedBook是一个开源的分布式文档数据库系统，支持海量数据存储和高并发查询。

## 技术架构

RedBook采用P2P架构实现去中心化数据管理，核心特性包括：
- ACID事务支持，保证数据一致性
- 自动分片和数据迁移
- 多副本容错机制
- 轻量级事务处理

技术栈包括Rust、Go和Python，主要用于数据同步场景。

## 安装步骤

### 环境要求

- Python 3.8+
- 至少4GB内存
- 50GB可用磁盘空间

### 安装命令

```bash
pip install redbook
redbook-server start
```

### 配置文件

创建 `redbook.yaml`：

```yaml
server:
  port: 6379
  host: 0.0.0.0
```

## 使用示例

首先导入库：

```python
from redbook import Client

client = Client('localhost:6379')
client.set('key', 'value')
result = client.get('key')
```

然后执行操作：

```python
doc = {'title': 'test', 'content': 'hello'}
client.save(doc)
```

## 常见问题

Q: 如何处理网络分区？
A: RedBook使用Raft共识算法保证一致性。"""


def test_context_断裂():
    """上下文断裂测试"""
    return """# Redis设计与实现

## 字符串对象

Redis的字符串对象是SDS（Simple Dynamic String）。SDS是一种简单动态字符串实现。SDS的特点是空间预分配和惰性删除，这使得它在处理短字符串时非常高效。

## 列表对象

列表对象底层使用压缩列表或双端链表实现。当列表元素较少时使用压缩列表以节省内存。压缩列表是一种特殊编码的顺序型数据结构，它将元素紧凑地存储在一起。列表对象的编码转换规则如下：

| 元素数量 | 编码方式 |
|---------|---------|
| < 512   | 压缩列表 |
| >= 512  | 双端链表 |

当列表对象从压缩列表转换为双端链表后，就不能再转回压缩列表。这种设计简化了实现但损失了一些灵活性。"""


def test_long_paragraph():
    """长段落测试"""
    return """# 技术文档

这是一个很长的段落。RedBook是一个高性能的分布式数据库系统，它支持水平扩展，能够处理海量数据。系统采用P2P架构，每个节点都是对等的，没有中心化瓶颈。这种设计使得整个系统具有高可用性和容错性。当某个节点发生故障时，其他节点可以继续提供服务。

另外还有一个很长的技术描述段落需要测试。向量数据库在现代AI应用中扮演着重要角色，它们能够将文本、图像等非结构化数据转换为高维向量，通过向量相似度计算实现语义检索。ChromaDB是一个轻量级的向量数据库，它使用Facebook的FAISS库作为底层索引，支持多种嵌入模型。嵌入模型将文本编码为固定维度的向量。"""


def run_comparison_test():
    """运行对比测试"""
    print("\n" + "="*70)
    print("分块策略对比测试")
    print("="*70)

    test_cases = [
        ("技术文档测试", test_with_technical_doc()),
        ("上下文断裂测试", test_context_断裂()),
        ("长段落测试", test_long_paragraph()),
    ]

    original_splitter = TextSplitter(chunk_size=300, chunk_overlap=30)
    enhanced_splitter = EnhancedTextSplitter(chunk_size=300, chunk_overlap=30)

    for name, doc in test_cases:
        print(f"\n{'='*70}")
        print(f"测试用例: {name}")
        print(f"{'='*70}")

        # 原始分块
        print("\n【原始分块策略】")
        original_chunks = original_splitter.split_text(doc)
        print(f"分块数量: {len(original_chunks)}")
        for i, chunk in enumerate(original_chunks, 1):
            preview = chunk[:100] + "..." if len(chunk) > 100 else chunk
            print(f"  块{i} ({len(chunk)}字):")
            print(f"    {preview}")

        # 增强分块
        print("\n【增强分块策略】")
        enhanced_chunks = enhanced_splitter.split_text(doc)
        print(f"分块数量: {len(enhanced_chunks)}")
        for i, chunk in enumerate(enhanced_chunks, 1):
            heading = chunk.get('heading', '')[:40] if chunk.get('heading') else "(无标题)"
            has_pre = "有" if chunk.get('pre_context') else "无"
            preview = chunk['content'][:80] + "..." if len(chunk['content']) > 80 else chunk['content']
            print(f"  块{i}:")
            print(f"    标题: {heading}")
            print(f"    Pre-context: {has_pre}")
            print(f"    内容: {preview}")
            if chunk.get('pre_context'):
                print(f"    前一句: ...{chunk['pre_context'][-50:]}")

        # 对比分析
        print("\n【对比总结】")
        print(f"  原始分块: {len(original_chunks)} 块")
        print(f"  增强分块: {len(enhanced_chunks)} 块")
        pre_context_count = sum(1 for c in enhanced_chunks if c.get('pre_context'))
        print(f"  含Pre-context块数: {pre_context_count}")

        # 句子完整性检查
        print("\n【句子完整性检查】")
        for i, chunk in enumerate(enhanced_chunks, 1):
            content = chunk['content']
            starts_ok = content and content[0] not in '，。！？；\n'
            ends_ok = content and content[-1] in '，。！？；\n'
            status = "✓" if (starts_ok and ends_ok) else "⚠"
            print(f"  块{i}: {status} 开头{'完整' if starts_ok else '截断'} | 结尾{'完整' if ends_ok else '截断'}")


def test_precontext_demo():
    """Pre-context检索效果演示"""
    print("\n" + "="*70)
    print("Pre-context 检索效果演示")
    print("="*70)

    test_doc = """# 用户认证系统

## 登录流程

用户登录时，系统首先验证用户名和密码。验证通过后，系统生成JWT令牌。

## 令牌刷新

令牌刷新是保持用户会话的有效机制。当令牌即将过期时，客户端需要请求刷新接口获取新令牌。

## 权限检查

权限检查发生在每个API请求之前。用户必须具有相应资源的管理权限才能执行操作。"""

    enhanced_splitter = EnhancedTextSplitter(chunk_size=150, chunk_overlap=20)
    chunks = enhanced_splitter.split_text(test_doc)

    print(f"\n文档分块数量: {len(chunks)}")
    print("\n分块详情:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n--- 块{i} ---")
        print(f"标题: {chunk.get('heading', '无')}")
        pre = chunk.get('pre_context', '')
        print(f"Pre-context: {pre if pre else '无'}")
        print(f"内容: {chunk['content'][:100]}...")

    print("\n\n" + "="*50)
    print("检索场景分析")
    print("="*50)
    print("""
场景: 用户问 "令牌刷新是如何工作的？"

分析:
- 查询关键词: 令牌刷新、工作
- "令牌刷新" 的定义在某个块中
- 该块的pre-context包含"系统生成JWT令牌"

效果: Pre-context提供了跨块语义连接，减少答案碎片化
""")


if __name__ == "__main__":
    run_comparison_test()
    test_precontext_demo()

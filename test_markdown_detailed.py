from storage.text_splitter import TextSplitter

ts = TextSplitter()

md_text = """# 第一章 项目概述

这是项目介绍的内容。

## 1.1 项目背景

项目背景的详细描述。

## 1.2 项目目标

项目目标的描述。

# 第二章 技术架构

## 2.1 系统架构

系统架构的详细说明。

```python
def hello():
    print('hello')
```

## 2.2 数据模型

数据模型的说明。

| 字段 | 类型 |
|------|------|
| id | int |
| name | str |
"""

chunks = ts.split_text_with_strategy(md_text, 'markdown', {'format': '.md'})
print(f'Generated {len(chunks)} chunks')
print()
for i, c in enumerate(chunks):
    print(f'=== Chunk {i} ===')
    print(f'chunk_type: {c["chunk_type"]}')
    print(f'heading: {c["heading"]}')
    print(f'pre_context: {repr(c["pre_context"][:50] if c["pre_context"] else "")}')
    print(f'content ({len(c["content"])} chars):')
    print(c['content'])
    print()
from storage.text_splitter import TextSplitter
import os

ts = TextSplitter()

# 创建测试 Word 文档
from docx import Document
from docx.shared import Pt

doc = Document()

# 添加标题 1
doc.add_heading('第一章 项目概述', level=1)

# 添加正文
p = doc.add_paragraph('这是项目介绍的内容。')

# 添加标题 2
doc.add_heading('1.1 项目背景', level=2)
doc.add_paragraph('项目背景的详细描述。')

# 添加标题 2
doc.add_heading('1.2 项目目标', level=2)
doc.add_paragraph('项目目标的描述。')

# 添加标题 1
doc.add_heading('第二章 技术架构', level=1)

# 添加标题 2
doc.add_heading('2.1 系统架构', level=2)
doc.add_paragraph('系统架构的详细说明。')

# 添加代码块内容（作为普通段落模拟）
code_para = doc.add_paragraph()
code_para.add_run("```python\ndef hello():\n    print('hello')\n```")

# 添加标题 2
doc.add_heading('2.2 数据模型', level=2)
doc.add_paragraph('数据模型的说明。')

# 添加表格
table = doc.add_table(rows=3, cols=2)
table.style = 'Light Grid Accent 1'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = '字段'
hdr_cells[1].text = '类型'
row1_cells = table.rows[1].cells
row1_cells[0].text = 'id'
row1_cells[1].text = 'int'
row2_cells = table.rows[2].cells
row2_cells[0].text = 'name'
row2_cells[1].text = 'str'

# 保存测试文档
test_file = 'C:\\Users\\LWB\\Desktop\\LLMRAG\\test_doc.docx'
doc.save(test_file)
print(f'Created test document: {test_file}')

# 测试分块
metadata = {'source': test_file}
chunks = ts.split_text_with_strategy('', 'word', metadata)

print(f'\nGenerated {len(chunks)} chunks')
print()
for i, c in enumerate(chunks):
    print(f'=== Chunk {i} ===')
    print(f'chunk_type: {c["chunk_type"]}')
    print(f'heading: {c["heading"]}')
    print(f'pre_context: {repr(c["pre_context"][:50] if c["pre_context"] else "")}')
    print(f'content ({len(c["content"])} chars):')
    print(c['content'][:100] + '...' if len(c['content']) > 100 else c['content'])
    print()

# 清理测试文件
if os.path.exists(test_file):
    os.remove(test_file)
    print(f'Cleaned up test file')
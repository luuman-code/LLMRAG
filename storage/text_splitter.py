# storage/text_splitter.py
"""
多策略文本分块系统 (Multi-Strategy Text Chunking System)

支持根据文档类型智能选择分块策略：
- PDF: 布局感知分块
- 代码: 语法结构分块
- Markdown: 结构化分块
- Word: 样式感知分块
- TXT: 通用文本分块（默认）
"""

import re
import os
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from config import rag_config


# ============================================================================
# 策略注册表
# ============================================================================

class ChunkingStrategyRegistry:
    """分块策略注册表 - 管理所有可用的分块策略"""

    _strategies: Dict[str, type] = {}
    _extensions: Dict[str, str] = {}  # 扩展名 -> 策略名

    @classmethod
    def register(cls, name: str, strategy_class: type, extensions: List[str] = None):
        """注册分块策略

        Args:
            name: 策略名称
            strategy_class: 策略类
            extensions: 支持的文件扩展名列表
        """
        cls._strategies[name] = strategy_class
        if extensions:
            for ext in extensions:
                cls._extensions[ext.lower()] = name

    @classmethod
    def get_strategy(cls, doc_type: str):
        """根据文档类型获取分块策略

        Args:
            doc_type: 文档类型（如 '.pdf', '.py', '.md', '.docx', '.txt'）

        Returns:
            分块策略实例
        """
        strategy_name = cls._extensions.get(doc_type.lower(), 'general')
        strategy_class = cls._strategies.get(strategy_name, GeneralTextChunkingStrategy)
        return strategy_class()

    @classmethod
    def list_strategies(cls) -> List[str]:
        """列出所有已注册策略"""
        return list(cls._strategies.keys())


# ============================================================================
# 基类定义
# ============================================================================

class BaseChunkingStrategy(ABC):
    """分块策略基类"""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or rag_config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or rag_config.CHUNK_OVERLAP

    @abstractmethod
    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """分块主方法

        Args:
            text: 文档文本内容
            metadata: 文档元数据（包含 format, source 等信息）

        Returns:
            List[dict]: 统一 chunk 格式:
                - content: str - 最终存入向量的文本（含必要的上下文字段拼接）
                - pre_context: str - 前一逻辑块的结尾句子（≤80字符）
                - heading: str - 当前块所属的章节/模块标题（用层级路径表示）
                - chunk_id: str - 唯一标识
                - chunk_type: str - 块类型：paragraph | code_block | table | heading | list_item 等
        """
        pass

    def _create_chunk(self, content: str, heading: str, pre_context: str,
                      chunk_type: str = "paragraph", chunk_id: str = "") -> Dict:
        """创建统一格式的 chunk 字典

        Args:
            content: chunk 文本内容
            heading: 当前章节标题
            pre_context: 前一 chunk 末尾内容
            chunk_type: 块类型 (paragraph | code_block | table | heading | list_item)
            chunk_id: 唯一标识
        """
        return {
            "content": content,
            "pre_context": pre_context,
            "heading": heading,
            "chunk_id": chunk_id,
            "chunk_type": chunk_type
        }

    def _extract_tail(self, text: str, max_chars: int = 80) -> str:
        """提取末尾内容作为 pre_context"""
        sentence_endings = re.compile(r'[。！？；\n]+')
        parts = sentence_endings.split(text)
        sentences = [s.strip() for s in parts if s.strip()]
        if not sentences:
            return ""
        tail = sentences[-1]
        if len(sentences) > 1:
            tail = sentences[-2] + sentences[-1]
        if len(tail) > max_chars:
            tail = tail[-max_chars:]
        return tail


# ============================================================================
# 通用文本分块策略（默认策略）
# ============================================================================

class GeneralTextChunkingStrategy(BaseChunkingStrategy):
    """通用文本分块策略 - 适用于普通文本文档

    策略特点：
    1. 句子级动态分块（不截断句子）
    2. Pre-context: 保留上一 chunk 的末尾 1-2 句
    3. Markdown 标题上下文
    4. 保护 Markdown 表格
    """

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        super().__init__(chunk_size, chunk_overlap)
        self.sentence_endings = re.compile(r'[。！？；\n]+')
        self.table_pattern = re.compile(r'\|[^\n]+\|[^\n]*\n\|[-:\s|]+\|[^\n]*\n(?:\|[^\n]+\|[^\n]*\n)*')

    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        if not text or not text.strip():
            return []

        tables = []
        protected_text = self._protect_tables(text, tables)

        lines = protected_text.split('\n')
        segments = []
        current_heading = ""
        current_lines = []

        for line in lines:
            stripped = line.strip()
            heading_match = re.match(r'^(#{1,6})\s+([^\n]+)', stripped)
            if heading_match and not stripped.startswith('```'):
                if current_lines:
                    segments.append((current_heading, '\n'.join(current_lines)))
                    current_lines = []
                current_heading = stripped
            else:
                current_lines.append(line)

        if current_lines:
            segments.append((current_heading, '\n'.join(current_lines)))

        chunks = []
        prev_tail = ""

        for heading, content in segments:
            if not content.strip():
                continue

            if len(content) > self.chunk_size:
                sentence_chunks = self._split_by_sentences(content)
                for sc in sentence_chunks:
                    if sc.strip():
                        chunks.append(self._make_chunk(sc, heading, prev_tail, tables))
                        prev_tail = self._extract_tail(sc)
            else:
                chunks.append(self._make_chunk(content, heading, prev_tail, tables))
                prev_tail = self._extract_tail(content)

        for chunk in chunks:
            chunk['content'] = self._restore_tables(chunk['content'], tables)
            chunk['pre_context'] = self._restore_tables(chunk['pre_context'], tables) if chunk['pre_context'] else ""

        chunks = [c for c in chunks if c['content'].strip()]
        for i, chunk in enumerate(chunks):
            chunk['chunk_id'] = f"chunk_{i}"

        return chunks

    def _make_chunk(self, content: str, heading: str, pre_context: str,
                   chunk_type: str = "paragraph") -> Dict:
        if heading and heading not in content[:100]:
            content = f"{heading}\n\n{content}"
        return self._create_chunk(content, heading, pre_context, chunk_type)

    def _split_by_sentences(self, text: str) -> List[str]:
        parts = self.sentence_endings.split(text)
        sentences = []
        for i in range(0, len(parts) - 1, 2):
            if parts[i].strip():
                sentences.append(parts[i] + parts[i + 1])
        if len(parts) % 2 == 1 and parts[-1].strip():
            sentences.append(parts[-1])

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
        def replace_table(match):
            tables.append(match.group(0))
            return f"__TABLE_{len(tables) - 1}__"
        return self.table_pattern.sub(replace_table, text)

    def _restore_tables(self, text: str, tables: List[str]) -> str:
        for i, table in enumerate(tables):
            text = text.replace(f"__TABLE_{i}__", table)
        return text


# ============================================================================
# PDF 分块策略
# ============================================================================

class PDFChunkingStrategy(BaseChunkingStrategy):
    """PDF 分块策略 - 适用于 PDF 文档

    基于布局感知和标题检测的分块方式：
    1. 使用 PyMuPDF (fitz) 提取文本块及字体、坐标信息
    2. 通过字体大小和粗体判断标题层级
    3. 根据 Y 坐标间距重建段落
    4. 表格单独生成 chunk_type="table" 的块
    5. 保留页面信息辅助答案溯源
    """

    # 标题层级识别阈值
    TITLE_SIZE_DIFF = 2  # 比正文字号大 2pt 以上视为标题

    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """PDF 分块主入口

        Args:
            text: PDF 文本内容（备用，如果无法打开文件时使用）
            metadata: 文档元数据，必须包含 'source' 字段指向 PDF 文件路径

        Returns:
            List[dict]: 分块结果列表
        """
        if not metadata or 'source' not in metadata:
            # 没有文件路径，回退到通用策略
            return self._fallback_to_general(text)

        file_path = metadata['source']
        if not os.path.exists(file_path):
            return self._fallback_to_general(text)

        try:
            return self._split_pdf_layout_aware(file_path, metadata)
        except ImportError:
            # PyMuPDF 未安装，回退到通用策略
            return self._fallback_to_general(text)
        except Exception as e:
            # 其他错误，回退到通用策略
            return self._fallback_to_general(text)

    def _fallback_to_general(self, text: str) -> List[Dict]:
        """回退到通用分块策略"""
        strategy = GeneralTextChunkingStrategy(self.chunk_size, self.chunk_overlap)
        chunks = strategy.split_text(text, {})
        for chunk in chunks:
            chunk['chunk_type'] = 'pdf'
        return chunks

    def _split_pdf_layout_aware(self, file_path: str, metadata: Dict) -> List[Dict]:
        """基于布局感知的 PDF 分块"""
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        chunks = []
        all_headings = []  # 存储 (y_coord, heading_text, level)
        prev_tail = ""

        for page_num, page in enumerate(doc):
            # 获取页面文本块
            page_dict = page.get_text("dict")
            blocks = page_dict.get("blocks", [])

            # 第一遍扫描：识别标题
            self._identify_headings_on_page(blocks, page_num, all_headings)

            # 第二遍扫描：重建段落并分块
            page_chunks = self._rebuild_and_chunk_page(
                blocks, page_num, all_headings, prev_tail
            )
            chunks.extend(page_chunks)

            if page_chunks:
                prev_tail = page_chunks[-1].get('pre_context', '')

        doc.close()

        # 分配 chunk_id
        for i, chunk in enumerate(chunks):
            chunk['chunk_id'] = f"pdf_chunk_{i}"

        return chunks

    def _identify_headings_on_page(self, blocks: List, page_num: int,
                                   all_headings: List):
        """识别页面上的标题"""
        # 收集该页面所有文本块的字体信息
        font_sizes = []
        for block in blocks:
            if block.get("type") == 0:  # 文本块
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        font_size = span.get("size", 0)
                        if font_size > 0:
                            font_sizes.append(font_size)

        if not font_sizes:
            return

        # 聚类出正文字号（众数）
        from collections import Counter
        font_counter = Counter(font_sizes)
        body_font_size = font_counter.most_common(1)[0][0]

        # 识别标题
        for block in blocks:
            if block.get("type") == 0:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        font_size = span.get("size", 0)
                        text = span.get("text", "").strip()

                        if not text:
                            continue

                        # 判断是否为标题：字体大于正文字号 或 粗体
                        is_bold = span.get("bold", False)
                        is_title = (font_size > body_font_size + self.TITLE_SIZE_DIFF) or is_bold

                        if is_title and len(text) < 100:  # 标题通常较短
                            # 判断标题层级
                            size_diff = font_size - body_font_size
                            if size_diff >= 6:
                                level = 1  # h1
                            elif size_diff >= 4:
                                level = 2  # h2
                            elif size_diff >= 2:
                                level = 3  # h3
                            else:
                                level = 4  # h4+

                            y_coord = block.get("bbox", [0, 0, 0, 0])[1]
                            all_headings.append((y_coord, text, level, page_num))

    def _rebuild_and_chunk_page(self, blocks: List, page_num: int,
                                all_headings: List, prev_tail: str) -> List[Dict]:
        """重建页面段落并进行分块"""
        chunks = []

        # 按 Y 坐标排序块
        text_blocks = [b for b in blocks if b.get("type") == 0]
        text_blocks.sort(key=lambda x: x.get("bbox", [0, 0, 0, 0])[1])

        # 合并相近的文本块形成段落
        paragraphs = self._merge_blocks_to_paragraphs(text_blocks)

        for para in paragraphs:
            para_text = para['text']
            para_y = para['y0']
            para_bbox = para['bbox']

            # 查找当前段落对应的标题路径
            heading_path = self._find_heading_path(para_y, page_num, all_headings)

            # 检测是否为表格（多列布局）
            is_table = self._is_table_block(para_bbox, text_blocks)

            if is_table:
                # 表格块
                chunk = self._create_chunk(
                    content=f"表格：{para_text}",
                    heading=heading_path,
                    pre_context=prev_tail,
                    chunk_type="table"
                )
                chunk['metadata'] = {'page': page_num + 1}
                chunks.append(chunk)
            else:
                # 文本段落，分块处理
                if len(para_text) <= self.chunk_size:
                    chunk = self._create_chunk(
                        content=para_text,
                        heading=heading_path,
                        pre_context=prev_tail,
                        chunk_type="paragraph"
                    )
                    chunk['metadata'] = {'page': page_num + 1}
                    chunks.append(chunk)
                    prev_tail = self._extract_tail(para_text)
                else:
                    # 段落过长，句子级切分
                    sub_chunks = self._split_by_sentences(para_text)
                    for sub_text in sub_chunks:
                        if sub_text.strip():
                            chunk = self._create_chunk(
                                content=sub_text,
                                heading=heading_path,
                                pre_context=prev_tail,
                                chunk_type="paragraph"
                            )
                            chunk['metadata'] = {'page': page_num + 1}
                            chunks.append(chunk)
                            prev_tail = self._extract_tail(sub_text)

        return chunks

    def _merge_blocks_to_paragraphs(self, blocks: List) -> List[Dict]:
        """将文本块合并为段落"""
        if not blocks:
            return []

        paragraphs = []
        current_para = {'text': '', 'y0': 0, 'y1': 0, 'bbox': [0, 0, 0, 0]}
        Y_THRESHOLD = 10  # Y 坐标相差小于此值视为同一段落

        for block in blocks:
            bbox = block.get("bbox", [0, 0, 0, 0])
            block_text = self._extract_block_text(block)

            if not block_text.strip():
                continue

            # 获取块内文本的Y范围
            block_y0 = bbox[1]
            block_y1 = bbox[3]

            if not current_para['text']:
                # 第一个块
                current_para = {
                    'text': block_text,
                    'y0': block_y0,
                    'y1': block_y1,
                    'bbox': bbox
                }
            elif abs(block_y0 - current_para['y1']) < Y_THRESHOLD:
                # 同一段落，合并
                current_para['text'] += '\n' + block_text
                current_para['y1'] = max(current_para['y1'], block_y1)
                current_para['bbox'][2] = max(current_para['bbox'][2], bbox[2])
                current_para['bbox'][3] = max(current_para['bbox'][3], bbox[3])
            else:
                # 新段落
                paragraphs.append(current_para)
                current_para = {
                    'text': block_text,
                    'y0': block_y0,
                    'y1': block_y1,
                    'bbox': bbox
                }

        # 最后一个段落
        if current_para['text']:
            paragraphs.append(current_para)

        return paragraphs

    def _extract_block_text(self, block: Dict) -> str:
        """提取文本块的内容"""
        lines = block.get("lines", [])
        texts = []
        for line in lines:
            line_texts = []
            for span in line.get("spans", []):
                line_texts.append(span.get("text", ""))
            if line_texts:
                texts.append("".join(line_texts))
        return "\n".join(texts)

    def _is_table_block(self, bbox: List, all_blocks: List) -> bool:
        """检测是否为表格块（多列布局）"""
        x0, y0, x1, y1 = bbox
        width = x1 - x0

        # 查找同 Y 范围内是否有多个文本块（多列）
        same_row_blocks = [
            b for b in all_blocks
            if abs(b.get("bbox", [0, 0, 0, 0])[1] - y0) < 10
            and b.get("bbox", [0, 0, 0, 0])[0] != x0  # 排除自己
        ]

        # 如果有多个块且水平位置明显不同，视为表格
        if len(same_row_blocks) >= 2:
            x_positions = [b.get("bbox", [0, 0, 0, 0])[0] for b in same_row_blocks]
            x_positions.append(x0)
            x_diff = max(x_positions) - min(x_positions)
            if x_diff > width * 0.5:  # 列之间有明显间隔
                return True

        return False

    def _find_heading_path(self, y_coord: float, page_num: int,
                          all_headings: List) -> str:
        """查找当前 Y 坐标对应的标题路径"""
        # 找到当前页面上方最近的标题
        relevant_headings = [
            (y, text, level) for y, text, level, pnum in all_headings
            if pnum == page_num and y < y_coord
        ]

        if not relevant_headings:
            # 尝试从前几页找最近的标题
            relevant_headings = [
                (y, text, level) for y, text, level, pnum in all_headings
                if pnum < page_num and y < y_coord
            ]

        if not relevant_headings:
            return ""

        # 按 Y 坐标降序排列，取最近的
        relevant_headings.sort(key=lambda x: x[0], reverse=True)

        # 构建标题路径
        path_parts = []
        for y, text, level in relevant_headings[:3]:  # 最多3级标题
            path_parts.append(text)

        return " > ".join(reversed(path_parts))

    def _split_by_sentences(self, text: str) -> List[str]:
        """句子级分块"""
        import re
        sentence_endings = re.compile(r'[。！？；\n]+')
        parts = sentence_endings.split(text)
        sentences = []

        for i in range(0, len(parts) - 1, 2):
            if parts[i].strip():
                sentences.append(parts[i] + parts[i + 1])
        if len(parts) % 2 == 1 and parts[-1].strip():
            sentences.append(parts[-1])

        # 合并为 chunks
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



# ============================================================================
# 代码分块策略
# ============================================================================

class CodeChunkingStrategy(BaseChunkingStrategy):
    """代码分块策略 - 适用于代码文件

    基于 AST/语法边界的分块方式：
    1. 使用 tree-sitter 解析代码 AST（如果可用）
    2. 提取 function_definition、class_definition 等节点
    3. 每个函数/类作为一个 chunk（建议 500-1500 字符）
    4. 过大的函数按内部逻辑块拆分，保留函数签名作为 heading
    5. 添加模块路径作为 heading 层级

    支持语言：Python, JavaScript, TypeScript, Java, C++, Go, Rust 等
    """

    # 代码文件扩展名映射
    SUPPORTED_EXTENSIONS = {
        '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.c', '.h',
        '.hpp', '.cs', '.go', '.rs', '.rb', '.php', '.swift', '.kt', '.scala'
    }

    # 语言到 tree-sitter 语言的映射
    TREE_SITTER_LANGUAGES = {
        '.py': 'python',
        '.js': 'javascript',
        '.ts': 'typescript',
        '.jsx': 'javascript',
        '.tsx': 'typescript',
        '.java': 'java',
        '.cpp': 'cpp',
        '.c': 'c',
        '.go': 'go',
        '.rs': 'rust',
    }

    # 代码块大小阈值
    MAX_CHUNK_SIZE = 1500

    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """代码分块主入口

        Args:
            text: 代码文本内容
            metadata: 文档元数据，必须包含 'source' 字段指向代码文件路径

        Returns:
            List[dict]: 分块结果列表
        """
        if not text or not text.strip():
            return []

        # 从 metadata 获取文件路径和语言
        file_path = None
        if metadata and 'source' in metadata:
            file_path = metadata['source']

        language = None
        if metadata and 'format' in metadata:
            ext = metadata['format'].lower()
            if ext in self.TREE_SITTER_LANGUAGES:
                language = self.TREE_SITTER_LANGUAGES[ext]
            elif ext in self.SUPPORTED_EXTENSIONS:
                language = ext[1:]  # 去掉点号

        # 获取模块路径（用于 heading）
        module_path = self._get_module_path(file_path)

        try:
            # 尝试使用 tree-sitter 解析
            return self._split_with_tree_sitter(text, language, module_path)
        except ImportError:
            # tree-sitter 未安装，回退到正则解析
            return self._split_with_regex(text, language, module_path)
        except Exception:
            # 其他错误，回退到正则解析
            return self._split_with_regex(text, language, module_path)

    def _get_module_path(self, file_path: str) -> str:
        """从文件路径提取模块路径"""
        if not file_path:
            return ""
        # 移除扩展名，获取相对路径
        import os
        base = os.path.splitext(file_path)[0]
        # 转换为模块路径风格（如 src/auth/user -> src.auth.user）
        module_parts = base.replace('\\', '/').split('/')
        return " > ".join(module_parts[-3:]) if len(module_parts) > 2 else " > ".join(module_parts)

    def _split_with_tree_sitter(self, text: str, language: str, module_path: str) -> List[Dict]:
        """使用 tree-sitter 解析并分块"""
        from tree_sitter_languages import get_parser
        from tree_sitter import Node

        parser = get_parser(language)
        tree = parser.parse(bytes(text, 'utf8'))

        chunks = []
        prev_tail = ""

        # 定义需要提取的节点类型
        target_node_types = {
            'function_definition', 'class_definition', 'method_definition',
            'function_declaration', 'class_declaration'
        }

        def walk_node(node: Node, class_stack: List[str] = []):
            nonlocal prev_tail, chunks

            node_type = node.type

            # 处理类定义
            if node_type == 'class_definition':
                # 获取类名
                class_name = self._get_node_name(node, text)
                class_stack = class_stack + [class_name] if class_stack else [class_name]

                # 类整体作为一个 chunk
                class_content = self._get_node_text(node, text)
                if len(class_content) > self.MAX_CHUNK_SIZE:
                    # 类过大，拆分
                    sub_chunks = self._split_large_code_block(class_content, class_name, language)
                    for i, sub in enumerate(sub_chunks):
                        heading = f"{module_path} > {class_name}" if module_path else class_name
                        chunk = self._create_chunk(
                            content=self._wrap_code_block(sub, language),
                            heading=heading,
                            pre_context=prev_tail,
                            chunk_type="class"
                        )
                        chunks.append(chunk)
                        prev_tail = self._extract_code_tail(sub)
                else:
                    heading = f"{module_path} > {class_name}" if module_path else class_name
                    chunk = self._create_chunk(
                        content=self._wrap_code_block(class_content, language),
                        heading=heading,
                        pre_context=prev_tail,
                        chunk_type="class"
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_code_tail(class_content)

            # 处理函数/方法定义
            elif node_type in {'function_definition', 'method_definition', 'function_declaration'}:
                func_name = self._get_node_name(node, text)
                func_content = self._get_node_text(node, text)

                # 确定 heading 路径
                if class_stack:
                    heading = f"{module_path} > {' > '.join(class_stack)} > {func_name}" if module_path else f"{' > '.join(class_stack)} > {func_name}"
                else:
                    heading = f"{module_path} > {func_name}" if module_path else func_name

                # 如果函数过大，按内部块拆分
                if len(func_content) > self.MAX_CHUNK_SIZE:
                    sub_chunks = self._split_large_code_block(func_content, func_name, language)
                    for sub in sub_chunks:
                        chunk = self._create_chunk(
                            content=self._wrap_code_block(sub, language),
                            heading=heading,
                            pre_context=prev_tail,
                            chunk_type="function"
                        )
                        chunks.append(chunk)
                        prev_tail = self._extract_code_tail(sub)
                else:
                    chunk = self._create_chunk(
                        content=self._wrap_code_block(func_content, language),
                        heading=heading,
                        pre_context=prev_tail,
                        chunk_type="function"
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_code_tail(func_content)

            # 递归遍历子节点
            for child in node.children:
                walk_node(child, class_stack)

        walk_node(tree.root_node, [])

        # 分配 chunk_id
        for i, chunk in enumerate(chunks):
            chunk['chunk_id'] = f"code_chunk_{i}"

        return chunks if chunks else self._split_with_regex(text, language, module_path)

    def _get_node_name(self, node, source: str) -> str:
        """获取节点名称（如函数名、类名）"""
        try:
            # 尝试获取标识符
            if hasattr(node, 'child_by_field_name'):
                name_node = node.child_by_field_name('name')
                if name_node:
                    return name_node.text.decode('utf8')
            # 回退：直接获取第一个标识符子节点
            for child in node.children:
                if child.type == 'identifier':
                    return child.text.decode('utf8')
        except:
            pass
        return node.type

    def _get_node_text(self, node, source: str) -> str:
        """获取节点对应的源代码"""
        try:
            start_byte = node.start_byte
            end_byte = node.end_byte
            return source[start_byte:end_byte]
        except:
            return node.text.decode('utf8') if hasattr(node, 'text') else str(node)

    def _split_large_code_block(self, code: str, name: str, language: str) -> List[str]:
        """拆分过大的代码块，按内部逻辑块分割"""
        import re

        chunks = []
        lines = code.split('\n')

        # 找到函数/类签名的行
        signature_end = 0
        for i, line in enumerate(lines):
            if ':' in line or '{' in line:
                signature_end = i
                break

        # 复合语句关键词
        compound_keywords = ['if', 'for', 'while', 'with', 'try', 'except', 'finally',
                           'def ', 'class ', 'async ', 'else:']

        current_chunk_lines = []
        current_size = 0

        for i, line in enumerate(lines[signature_end + 1:], start=signature_end + 1):
            # 检测缩进变化（新的逻辑块开始）
            stripped = line.strip()
            if stripped and not stripped.startswith('#'):
                indent = len(line) - len(line.lstrip())

                # 如果遇到减少的缩进（退出当前块），检查是否需要分割
                if current_size + len(line) > self.MAX_CHUNK_SIZE and current_chunk_lines:
                    chunks.append('\n'.join(current_chunk_lines))
                    current_chunk_lines = []
                    current_size = 0

            current_chunk_lines.append(line)
            current_size += len(line)

        if current_chunk_lines:
            chunks.append('\n'.join(current_chunk_lines))

        # 如果分割后仍然过大，使用更简单的行分割
        result = []
        for chunk in chunks:
            if len(chunk) > self.MAX_CHUNK_SIZE:
                # 按行数平均分割
                chunk_lines = chunk.split('\n')
                mid = len(chunk_lines) // 2
                if mid > 0:
                    result.append('\n'.join(chunk_lines[:mid]))
                    result.append('\n'.join(chunk_lines[mid:]))
                else:
                    result.append(chunk)
            else:
                result.append(chunk)

        return result if result else [code]

    def _split_with_regex(self, text: str, language: str, module_path: str) -> List[Dict]:
        """使用正则表达式进行代码分块（回退方案）"""
        import re

        chunks = []
        prev_tail = ""

        # 语言对应的函数/类定义正则
        patterns = {
            'python': {
                'class': r'class\s+(\w+)(?:\([^)]*\))?\s*:',
                'function': r'(?:def|async\s+def)\s+(\w+)\s*\([^)]*\)\s*(?:->\s*\w+)?\s*:',
            },
            'javascript': {
                'function': r'(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>|\w+\s*=>))',
                'class': r'class\s+(\w+)(?:\s+extends\s+\w+)?\s*\{',
            },
            'typescript': {
                'function': r'(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>|\w+\s*=>))',
                'class': r'class\s+(\w+)(?:\s+extends\s+\w+)?\s*\{',
            },
            'java': {
                'class': r'(?:public|private|protected)?\s*(?:static)?\s*class\s+(\w+)',
                'function': r'(?:public|private|protected)?\s*(?:static)?\s*(?:\w+)\s+(\w+)\s*\([^)]*\)\s*(?:throws\s+\w+)?\s*\{',
            },
            'cpp': {
                'class': r'class\s+(\w+)(?:\s*:\s*(?:public|private|protected)\s+\w+)?\s*\{',
                'function': r'(?:[\w*&]+\s+)+(\w+)\s*\([^)]*\)\s*(?:const)?\s*\{',
            },
            'go': {
                'class': r'type\s+(\w+)\s+struct\s*\{',  # Go 没有 class，用 struct
                'function': r'func\s+(?:\([^)]+\)\s*)?(\w+)\s*\([^)]*\)',
            },
            'rust': {
                'class': r'struct\s+(\w+)',
                'function': r'fn\s+(\w+)',
            },
        }

        # 获取当前语言的模式
        lang_patterns = patterns.get(language, patterns.get('python', {}))

        # 提取所有定义的位置
        definitions = []

        # 查找类定义
        class_pattern = lang_patterns.get('class', '')
        if class_pattern:
            for match in re.finditer(class_pattern, text, re.MULTILINE):
                name = match.group(1) if match.groups() else 'Unknown'
                definitions.append((match.start(), 'class', name))

        # 查找函数定义
        func_pattern = lang_patterns.get('function', '')
        if func_pattern:
            for match in re.finditer(func_pattern, text, re.MULTILINE):
                name = match.group(1) if match.groups() else match.group(2) if len(match.groups()) > 1 else 'Unknown'
                definitions.append((match.start(), 'function', name))

        # 按位置排序
        definitions.sort(key=lambda x: x[0])

        # 分割代码块
        for i, (start_pos, def_type, name) in enumerate(definitions):
            # 确定代码块的结束位置
            if i + 1 < len(definitions):
                end_pos = definitions[i + 1][0]
            else:
                end_pos = len(text)

            code_block = text[start_pos:end_pos].strip()

            if not code_block:
                continue

            # 构建 heading
            if module_path:
                heading = f"{module_path} > {name}"
            else:
                heading = name

            # 确定 chunk_type
            chunk_type = "class" if def_type == 'class' else "function"

            # 如果代码块过大，拆分
            if len(code_block) > self.MAX_CHUNK_SIZE:
                sub_chunks = self._split_large_code_block(code_block, name, language)
                for sub in sub_chunks:
                    chunk = self._create_chunk(
                        content=self._wrap_code_block(sub, language),
                        heading=heading,
                        pre_context=prev_tail,
                        chunk_type=chunk_type
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_code_tail(sub)
            else:
                chunk = self._create_chunk(
                    content=self._wrap_code_block(code_block, language),
                    heading=heading,
                    pre_context=prev_tail,
                    chunk_type=chunk_type
                )
                chunks.append(chunk)
                prev_tail = self._extract_code_tail(code_block)

        # 分配 chunk_id
        for i, chunk in enumerate(chunks):
            chunk['chunk_id'] = f"code_chunk_{i}"

        return chunks

    def _wrap_code_block(self, code: str, language: str) -> str:
        """将代码包装为 markdown 代码块"""
        lang = language or 'text'
        return f"```{lang}\n{code.strip()}\n```"

    def _extract_code_tail(self, code: str, max_chars: int = 80) -> str:
        """提取代码块末尾的注释或语句作为 pre_context"""
        import re
        lines = code.split('\n')

        # 尝试获取最后几行的注释或语句
        tail_lines = []
        for line in reversed(lines[-5:]):
            stripped = line.strip()
            if stripped:
                tail_lines.append(stripped)
            if len(tail_lines) >= 2:
                break

        if not tail_lines:
            return ""

        tail = ' '.join(reversed(tail_lines))
        if len(tail) > max_chars:
            tail = tail[-max_chars:]

        return tail

    def _extract_tail(self, text: str, max_chars: int = 80) -> str:
        """继承基类的 _extract_tail，但用于代码"""
        return self._extract_code_tail(text, max_chars)


# ============================================================================
# Markdown 分块策略（预留位置）
# ============================================================================

class MarkdownChunkingStrategy(BaseChunkingStrategy):
    """Markdown 分块策略 - 适用于 Markdown 文档

    实现功能：
    1. 标题层级结构感知
    2. 代码块保护（独立成块）
    3. 表格保护（独立成块）
    4. 列表项完整性保持
    """

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        super().__init__(chunk_size, chunk_overlap)
        # 标题正则：# 标题内容
        self.heading_pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
        # 代码块正则
        self.code_block_pattern = re.compile(r'(```[\w]*\n[\s\S]*?```)')
        # 表格正则
        self.table_pattern = re.compile(r'(\|[^\n]+\|[^\n]*\n\|[-:\s|]+\|[^\n]*\n(?:\|[^\n]+\|[^\n]*\n)*)')
        # 标题过滤正则
        self.heading_filter_pattern = re.compile(r'^#{1,6}\s+.+$', re.MULTILINE)

    def _extract_tail(self, text: str, max_chars: int = 80) -> str:
        """提取末尾内容作为 pre_context，过滤 markdown 标题"""
        # 先移除 markdown 标题行
        lines = text.split('\n')
        content_lines = []
        in_code_block = False

        for line in lines:
            # 跟踪是否在代码块内
            if line.strip().startswith('```'):
                in_code_block = not in_code_block
                continue
            if in_code_block:
                continue
            # 过滤标题行
            if not self.heading_filter_pattern.match(line.strip()):
                content_lines.append(line)

        clean_text = '\n'.join(content_lines)

        # 按句子结束符分割
        sentence_endings = re.compile(r'[。！？；\n]+')
        parts = sentence_endings.split(clean_text)
        sentences = [s.strip() for s in parts if s.strip()]

        if not sentences:
            return ""
        tail = sentences[-1]
        if len(sentences) > 1:
            tail = sentences[-2] + sentences[-1]
        if len(tail) > max_chars:
            tail = tail[-max_chars:]
        return tail

    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        if not text or not text.strip():
            return []

        # 1. 解析所有标题
        headings = self._parse_headings(text)

        # 2. 构建标题区间
        sections = self._build_sections(text, headings)

        # 3. 分块处理
        chunks = []
        prev_tail = ""
        chunk_index = 0

        for section in sections:
            section_text = section['content']
            heading_path = section['heading_path']
            heading_level = section['level']

            # 查找section中的特殊块（代码块和表格）
            special_blocks = self._find_special_blocks(section_text, text, section['start'])

            if special_blocks:
                # 有特殊块，需要分割处理
                sub_chunks, prev_tail, chunk_index = self._split_with_special_blocks(
                    section_text, heading_path, heading_level, special_blocks,
                    prev_tail, chunk_index
                )
                chunks.extend(sub_chunks)
            elif len(section_text) > self.chunk_size and section['has_children']:
                # 内容过长且有子标题，递归拆分
                sub_chunks = self._split_large_section(section, prev_tail, chunk_index)
                for sub_chunk in sub_chunks:
                    chunks.append(sub_chunk)
                    prev_tail = self._extract_tail(sub_chunk['content'])
                    chunk_index += 1
            else:
                # 普通段落
                content = section_text.strip()
                if content:
                    final_content = self._add_heading_prefix(content, heading_path, heading_level)
                    chunk = self._create_chunk(
                        content=final_content,
                        heading=heading_path,
                        pre_context=prev_tail,
                        chunk_type='paragraph',
                        chunk_id=f"md_{chunk_index}"
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_tail(final_content)
                    chunk_index += 1

        return chunks

    def _find_special_blocks(self, section_text: str, full_text: str, section_start: int) -> List[Dict]:
        """查找section中的代码块和表格，返回绝对位置"""
        blocks = []

        # 查找代码块
        for match in self.code_block_pattern.finditer(section_text):
            abs_start = section_start + match.start()
            abs_end = section_start + match.end()
            blocks.append({
                'type': 'code',
                'content': match.group(1),
                'abs_start': abs_start,
                'abs_end': abs_end,
                'rel_start': match.start(),
                'rel_end': match.end()
            })

        # 查找表格
        for match in self.table_pattern.finditer(section_text):
            abs_start = section_start + match.start()
            abs_end = section_start + match.end()
            # 检查是否已经存在（避免重复）
            if not any(b['abs_start'] == abs_start for b in blocks):
                blocks.append({
                    'type': 'table',
                    'content': match.group(1),
                    'abs_start': abs_start,
                    'abs_end': abs_end,
                    'rel_start': match.start(),
                    'rel_end': match.end()
                })

        # 按相对位置排序
        blocks.sort(key=lambda x: x['rel_start'])
        return blocks

    def _split_with_special_blocks(self, section_text: str, heading_path: str,
                                   heading_level: int, special_blocks: List[Dict],
                                   prev_tail: str, chunk_index: int) -> tuple:
        """分割包含特殊块的section"""
        chunks = []
        current_pos = 0

        for block in special_blocks:
            # 处理特殊块之前的文本
            if current_pos < block['rel_start']:
                normal_text = section_text[current_pos:block['rel_start']].strip()
                if normal_text:
                    content = self._add_heading_prefix(normal_text, heading_path, heading_level)
                    chunk = self._create_chunk(
                        content=content,
                        heading=heading_path,
                        pre_context=prev_tail,
                        chunk_type='paragraph',
                        chunk_id=f"md_{chunk_index}"
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_tail(content)
                    chunk_index += 1

            # 处理特殊块（代码块或表格），作为独立chunk
            chunk = self._create_chunk(
                content=block['content'],
                heading=heading_path,
                pre_context=prev_tail,
                chunk_type=block['type'],
                chunk_id=f"md_{chunk_index}"
            )
            chunks.append(chunk)
            prev_tail = self._extract_tail(block['content'])
            chunk_index += 1

            current_pos = block['rel_end']

        # 处理最后剩余的文本
        if current_pos < len(section_text):
            remaining_text = section_text[current_pos:].strip()
            if remaining_text:
                content = self._add_heading_prefix(remaining_text, heading_path, heading_level)
                chunk = self._create_chunk(
                    content=content,
                    heading=heading_path,
                    pre_context=prev_tail,
                    chunk_type='paragraph',
                    chunk_id=f"md_{chunk_index}"
                )
                chunks.append(chunk)
                prev_tail = self._extract_tail(content)
                chunk_index += 1

        return chunks, prev_tail, chunk_index

    def _add_heading_prefix(self, content: str, heading_path: str, level: int) -> str:
        """为content添加标题前缀，使用markdown格式"""
        if not heading_path:
            return content
        parts = heading_path.split(' > ')
        last_heading = parts[-1]
        # 使用当前section的层级来生成#标记
        marker = '#' * min(level, 6)
        return f"{marker} {last_heading}\n\n{content}"

    def _parse_headings(self, text: str) -> List[Dict]:
        """解析所有标题"""
        headings = []
        for match in self.heading_pattern.finditer(text):
            level = len(match.group(1))
            title = match.group(2).strip()
            headings.append({
                'level': level,
                'title': title,
                'start': match.start(),
                'end': match.end()
            })
        return headings

    def _build_sections(self, text: str, headings: List[Dict]) -> List[Dict]:
        """构建标题区间"""
        sections = []

        if not headings:
            sections.append({
                'level': 0,
                'title': '',
                'heading_path': '',
                'content': text,
                'start': 0,
                'end': len(text),
                'has_children': False
            })
            return sections

        for i, heading in enumerate(headings):
            start = heading['end']
            end = headings[i + 1]['start'] if i + 1 < len(headings) else len(text)
            content = text[start:end]

            heading_path = self._get_heading_path(headings, i)

            has_children = False
            if i + 1 < len(headings):
                has_children = headings[i + 1]['level'] > heading['level']

            sections.append({
                'level': heading['level'],
                'title': heading['title'],
                'heading_path': heading_path,
                'content': content,
                'start': start,
                'end': end,
                'has_children': has_children
            })

        return sections

    def _get_heading_path(self, headings: List[Dict], index: int) -> str:
        """构建标题路径"""
        current = headings[index]
        path_parts = [current['title']]

        for i in range(index - 1, -1, -1):
            if headings[i]['level'] < current['level']:
                path_parts.insert(0, headings[i]['title'])
                current = headings[i]

        return ' > '.join(path_parts)

    def _split_large_section(self, section: Dict, prev_tail: str, start_index: int) -> List[Dict]:
        """递归拆分过大的section"""
        chunks = []
        text = section['content']
        heading_path = section['heading_path']
        section_level = section['level']

        sub_headings = []
        for match in self.heading_pattern.finditer(text):
            sub_headings.append({
                'level': len(match.group(1)),
                'title': match.group(2).strip(),
                'start': match.start(),
                'end': match.end()
            })

        if not sub_headings:
            return self._split_by_paragraphs(text, heading_path, section_level, prev_tail, start_index)

        chunk_index = start_index
        current_heading = heading_path
        current_start = 0

        for i, sub_h in enumerate(sub_headings):
            if sub_h['level'] <= section_level:
                continue

            if current_start < sub_h.start:
                content_piece = text[current_start:sub_h.start].strip()
                if content_piece:
                    content = self._add_heading_prefix(content_piece, current_heading, sub_h['level'])
                    chunk = self._create_chunk(
                        content=content,
                        heading=current_heading,
                        pre_context=prev_tail,
                        chunk_type='paragraph',
                        chunk_id=f"md_{chunk_index}"
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_tail(content)
                    chunk_index += 1

            current_heading = heading_path + ' > ' + sub_h['title'] if heading_path else sub_h['title']
            current_start = sub_h['end']

        if current_start < len(text):
            content_piece = text[current_start:].strip()
            if content_piece:
                content = self._add_heading_prefix(content_piece, current_heading, section_level)
                chunk = self._create_chunk(
                    content=content,
                    heading=current_heading,
                    pre_context=prev_tail,
                    chunk_type='paragraph',
                    chunk_id=f"md_{chunk_index}"
                )
                chunks.append(chunk)

        return chunks

    def _split_by_paragraphs(self, text: str, heading: str, level: int,
                            prev_tail: str, start_index: int) -> List[Dict]:
        """按段落分块"""
        chunks = []
        paragraphs = text.split('\n\n')

        current_chunk = []
        current_len = 0
        chunk_index = start_index

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if current_len + len(para) <= self.chunk_size:
                current_chunk.append(para)
                current_len += len(para)
            else:
                if current_chunk:
                    content = self._add_heading_prefix('\n\n'.join(current_chunk), heading, level)
                    chunk = self._create_chunk(
                        content=content,
                        heading=heading,
                        pre_context=prev_tail,
                        chunk_type='paragraph',
                        chunk_id=f"md_{chunk_index}"
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_tail(content)
                    chunk_index += 1

                current_chunk = [para]
                current_len = len(para)

        if current_chunk:
            content = self._add_heading_prefix('\n\n'.join(current_chunk), heading, level)
            chunk = self._create_chunk(
                content=content,
                heading=heading,
                pre_context=prev_tail,
                chunk_type='paragraph',
                chunk_id=f"md_{chunk_index}"
            )
            chunks.append(chunk)

        return chunks


# ============================================================================
# Word 分块策略（预留位置）
# ============================================================================

class WordChunkingStrategy(BaseChunkingStrategy):
    """Word 分块策略 - 适用于 Word 文档 (.docx)

    实现功能：
    1. 样式感知（标题1、标题2、正文样式识别）
    2. 段落结构保持
    3. 表格和列表保护
    4. 图片 alt text 提取
    """

    # 标题样式关键词
    HEADING_KEYWORDS = ['heading', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', '标题']

    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """Word 分块主入口

        Args:
            text: 文档文本内容（备用）
            metadata: 文档元数据，必须包含 'source' 字段指向 docx 文件路径

        Returns:
            List[dict]: 分块结果列表
        """
        if not metadata or 'source' not in metadata:
            return self._fallback_to_general(text)

        file_path = metadata['source']
        if not os.path.exists(file_path):
            return self._fallback_to_general(text)

        try:
            return self._split_docx_style_aware(file_path, metadata)
        except ImportError:
            return self._fallback_to_general(text)
        except Exception as e:
            return self._fallback_to_general(text)

    def _fallback_to_general(self, text: str) -> List[Dict]:
        """回退到通用分块策略"""
        strategy = GeneralTextChunkingStrategy(self.chunk_size, self.chunk_overlap)
        chunks = strategy.split_text(text, {})
        for chunk in chunks:
            chunk['chunk_type'] = 'word'
        return chunks

    def _split_docx_style_aware(self, file_path: str, metadata: Dict) -> List[Dict]:
        """基于样式感知的 Word 文档分块"""
        from docx import Document

        doc = Document(file_path)
        chunks = []
        prev_tail = ""
        chunk_index = 0

        # 解析所有段落和元素
        elements = self._parse_docx_elements(doc)

        if not elements:
            return self._fallback_to_general("")

        # 构建标题层级结构
        sections = self._build_sections(elements)

        # 分块处理
        for section in sections:
            section_chunks, prev_tail, chunk_index = self._chunk_section(
                section, prev_tail, chunk_index
            )
            chunks.extend(section_chunks)

        return chunks

    def _parse_docx_elements(self, doc) -> List[Dict]:
        """解析 docx 文档的所有元素（段落和表格）"""
        elements = []
        current_heading = ""
        current_level = 0
        heading_path = ""

        # 解析段落
        for para in doc.paragraphs:
            text = para.text.strip()
            style_name = para.style.name if para.style else ''

            if self._is_heading_style(style_name):
                level = self._get_heading_level(style_name)
                current_heading = text
                current_level = level
                # 构建 heading_path
                heading_path = self._build_heading_path(doc, para, current_level)
                elements.append({
                    'type': 'heading',
                    'text': text,
                    'style': style_name,
                    'level': level,
                    'heading_path': heading_path
                })
            else:
                elements.append({
                    'type': 'paragraph',
                    'text': text,
                    'style': style_name,
                    'level': 0,
                    'heading': current_heading,
                    'heading_level': current_level,
                    'heading_path': heading_path
                })

        # 解析表格
        for table in doc.tables:
            table_text = self._table_to_markdown(table)
            elements.append({
                'type': 'table',
                'text': table_text,
                'heading': current_heading,
                'heading_level': current_level,
                'heading_path': heading_path
            })

        return elements

    def _build_heading_path(self, doc, current_para, current_level: int) -> str:
        """构建当前标题的完整路径"""
        path_parts = [current_para.text]

        # 找到当前段落在 paragraphs 中的索引（通过文本比较）
        current_idx = None
        for i, para in enumerate(doc.paragraphs):
            if para.text == current_para.text and self._is_heading_style(para.style.name if para.style else ''):
                # 进一步确认是同一个标题
                if para.text == current_para.text:
                    current_idx = i
                    break

        if current_idx is None:
            return current_para.text

        # 向前查找更高层级的标题
        for i in range(current_idx - 1, -1, -1):
            para = doc.paragraphs[i]
            style_name = para.style.name if para.style else ''
            if self._is_heading_style(style_name):
                level = self._get_heading_level(style_name)
                if level < current_level:
                    path_parts.insert(0, para.text)
                    current_level = level

        return ' > '.join(path_parts)

    def _get_paragraph_text(self, para) -> str:
        """获取段落文本"""
        text_parts = []
        for run in para.iter():
            if run.text:
                text_parts.append(run.text)
        return ''.join(text_parts)

    def _get_paragraph_style(self, para) -> str:
        """获取段落样式名称"""
        pPr = para.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pPr')
        if pPr is not None:
            pStyle = pPr.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pStyle')
            if pStyle is not None:
                return pStyle.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val', '')
        return ''

    def _is_heading_style(self, style_name: str) -> bool:
        """判断是否为标题样式"""
        if not style_name:
            return False
        style_lower = style_name.lower()
        return any(keyword in style_lower for keyword in self.HEADING_KEYWORDS)

    def _get_heading_level(self, style_name: str) -> int:
        """从样式名中提取标题级别"""
        style_lower = style_name.lower()

        # 直接检测 H1-H6
        import re
        h_match = re.search(r'h(\d)', style_lower)
        if h_match:
            return int(h_match.group(1))

        # 检测 "标题 1" 格式
        title_match = re.search(r'标题\s*图?(\d)', style_lower)
        if title_match:
            return int(title_match.group(1))

        # 检测 "heading 1" 格式
        heading_match = re.search(r'heading\s*(\d)', style_lower)
        if heading_match:
            return int(heading_match.group(1))

        # 默认返回 1
        return 1

    def _table_to_markdown(self, table) -> str:
        """将 docx 表格转换为 markdown 格式"""
        md_rows = []
        for i, row in enumerate(table.rows):
            cells = [cell.text.strip() for cell in row.cells]
            md_rows.append('| ' + ' | '.join(cells) + ' |')
            if i == 0:
                md_rows.append('| ' + ' | '.join(['---'] * len(cells)) + ' |')

        return '\n'.join(md_rows)

    def _build_sections(self, elements: List[Dict]) -> List[Dict]:
        """根据元素构建区块"""
        sections = []
        current_section = None

        for elem in elements:
            if elem['type'] == 'heading':
                # 开始新 section
                if current_section and current_section['content']:
                    sections.append(current_section)

                current_section = {
                    'level': elem['level'],
                    'title': elem['text'],
                    'heading_path': elem['heading_path'],
                    'content': [],
                    'has_children': False
                }
            else:
                if current_section is None:
                    # 文档开头没有标题，创建默认 section
                    current_section = {
                        'level': 0,
                        'title': '',
                        'heading_path': '',
                        'content': [],
                        'has_children': False
                    }

                current_section['content'].append(elem)

        # 添加最后一个 section
        if current_section and current_section['content']:
            sections.append(current_section)

        return sections

    def _chunk_section(self, section: Dict, prev_tail: str, start_index: int) -> tuple:
        """对 section 进行分块"""
        chunks = []
        chunk_index = start_index
        content_elements = section['content']

        i = 0
        while i < len(content_elements):
            elem = content_elements[i]

            if elem['type'] == 'table':
                # 表格作为独立 chunk
                chunk = self._create_chunk(
                    content=elem['text'],
                    heading=section['heading_path'],
                    pre_context=prev_tail,
                    chunk_type='table',
                    chunk_id=f"docx_{chunk_index}"
                )
                chunks.append(chunk)
                prev_tail = self._extract_tail(elem['text'])
                chunk_index += 1

            elif elem['type'] == 'paragraph':
                text = elem['text'].strip()
                if not text:
                    i += 1
                    continue

                # 检查是否为列表项
                list_item = self._detect_list_item(text)
                if list_item:
                    # 收集连续列表项
                    list_items = [list_item]
                    list_start = i + 1
                    while list_start < len(content_elements):
                        next_elem = content_elements[list_start]
                        if next_elem['type'] == 'paragraph':
                            next_text = next_elem['text'].strip()
                            next_list = self._detect_list_item(next_text)
                            if next_list:
                                list_items.append(next_list)
                                list_start += 1
                            else:
                                break
                        else:
                            break

                    # 合并列表项
                    list_text = '\n'.join(list_items)
                    chunk = self._create_chunk(
                        content=list_text,
                        heading=section['heading_path'],
                        pre_context=prev_tail,
                        chunk_type='list',
                        chunk_id=f"docx_{chunk_index}"
                    )
                    chunks.append(chunk)
                    prev_tail = self._extract_tail(list_text)
                    chunk_index += 1
                    i = list_start
                    continue

                # 普通段落
                content = self._add_heading_prefix(text, section['heading_path'], section['level'])
                chunk = self._create_chunk(
                    content=content,
                    heading=section['heading_path'],
                    pre_context=prev_tail,
                    chunk_type='paragraph',
                    chunk_id=f"docx_{chunk_index}"
                )
                chunks.append(chunk)
                prev_tail = self._extract_tail(content)
                chunk_index += 1

            i += 1

        return chunks, prev_tail, chunk_index

    def _detect_list_item(self, text: str) -> Optional[str]:
        """检测文本是否为列表项，返回 markdown 格式列表项"""
        import re
        # 检测常见列表格式
        patterns = [
            r'^[\-\*\+]\s+(.+)',  # Markdown 无序列表
            r'^(\d+)[\.、]\s+(.+)',  # 有序列表
            r'^[\u25CF\u25CB\u25A0\u25A1]\s+(.+)',  # 圆点方块等符号
        ]

        for pattern in patterns:
            match = re.match(pattern, text.strip())
            if match:
                content = match.group(1) if match.lastindex == 1 else match.group(2)
                return f"- {content}"

        return None

    def _add_heading_prefix(self, content: str, heading_path: str, level: int) -> str:
        """为 content 添加标题前缀，使用 markdown 格式"""
        if not heading_path:
            return content
        parts = heading_path.split(' > ')
        last_heading = parts[-1]
        marker = '#' * min(level, 6)
        return f"{marker} {last_heading}\n\n{content}"

    def _extract_tail(self, text: str, max_chars: int = 80) -> str:
        """提取末尾内容作为 pre_context"""
        if not text:
            return ""

        lines = text.split('\n')
        content_lines = []
        in_code_block = False

        for line in lines:
            # 跳过代码块标记
            if line.strip().startswith('```'):
                in_code_block = not in_code_block
                continue
            if in_code_block:
                continue
            # 跳过 markdown 标题行 (## 或 ========)
            stripped = line.strip()
            if re.match(r'^#{1,6}\s+', stripped) or re.match(r'^={1,6}\s+', stripped):
                continue
            # 跳过分隔线
            if re.match(r'^[\-\*=_]{3,}$', stripped):
                continue
            content_lines.append(line)

        clean_text = '\n'.join(content_lines)

        # 按句子结束符分割
        sentence_endings = re.compile(r'[。！？；\.\!\?\;]+')
        parts = sentence_endings.split(clean_text)
        sentences = [s.strip() for s in parts if s.strip()]

        if not sentences:
            return ""
        tail = sentences[-1]
        if len(sentences) > 1:
            tail = sentences[-2] + sentences[-1]
        if len(tail) > max_chars:
            tail = tail[-max_chars:]
        return tail

    def _create_chunk(self, content: str, heading: str, pre_context: str,
                     chunk_type: str, chunk_id: str) -> Dict:
        """创建分块结果"""
        return {
            'content': content,
            'heading': heading,
            'pre_context': pre_context,
            'chunk_type': chunk_type,
            'chunk_id': chunk_id
        }


# ============================================================================
# 策略工厂
# ============================================================================

class TextSplitter:
    """文本分块器 - 智能选择分块策略

    根据文档类型自动选择合适的分块策略：
    - .pdf -> PDFChunkingStrategy
    - .py/.js/.java 等代码文件 -> CodeChunkingStrategy
    - .md -> MarkdownChunkingStrategy
    - .docx -> WordChunkingStrategy
    - 其他 -> GeneralTextChunkingStrategy
    """

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or rag_config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or rag_config.CHUNK_OVERLAP

        # 注册策略
        self._register_strategies()

    def _register_strategies(self):
        """注册所有分块策略"""
        # 注册策略及其支持的文件扩展名
        ChunkingStrategyRegistry.register(
            'pdf', PDFChunkingStrategy,
            ['.pdf']
        )
        ChunkingStrategyRegistry.register(
            'code', CodeChunkingStrategy,
            list(CodeChunkingStrategy.SUPPORTED_EXTENSIONS)
        )
        ChunkingStrategyRegistry.register(
            'markdown', MarkdownChunkingStrategy,
            ['.md', '.markdown']
        )
        ChunkingStrategyRegistry.register(
            'word', WordChunkingStrategy,
            ['.docx']
        )
        ChunkingStrategyRegistry.register(
            'general', GeneralTextChunkingStrategy,
            ['.txt', '.text', '.log']
        )

    def split_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """分块主入口 - 智能选择策略

        Args:
            text: 文档文本内容
            metadata: 文档元数据（必须包含 'format' 字段）

        Returns:
            List[dict]: 分块结果列表
        """
        if not text or not text.strip():
            return []

        # 从 metadata 获取文档类型
        doc_format = None
        if metadata:
            doc_format = metadata.get('format')
            # 如果没有 format，尝试从 source 路径推断
            if not doc_format and 'source' in metadata:
                doc_format = os.path.splitext(metadata['source'])[1]

        # 获取对应的分块策略
        strategy = ChunkingStrategyRegistry.get_strategy(doc_format or '')

        # 使用策略分块
        chunks = strategy.split_text(text, metadata)

        return chunks

    def split_text_with_strategy(self, text: str, strategy_name: str,
                                  metadata: Dict = None) -> List[Dict]:
        """使用指定策略分块

        Args:
            text: 文档文本内容
            strategy_name: 策略名称 ('pdf', 'code', 'markdown', 'word', 'general')
            metadata: 文档元数据

        Returns:
            List[dict]: 分块结果列表
        """
        strategy_class = ChunkingStrategyRegistry._strategies.get(strategy_name)
        if not strategy_class:
            strategy_class = GeneralTextChunkingStrategy

        strategy = strategy_class(self.chunk_size, self.chunk_overlap)
        return strategy.split_text(text, metadata)

    @staticmethod
    def list_available_strategies() -> List[str]:
        """列出所有可用的分块策略"""
        return ChunkingStrategyRegistry.list_strategies()


# ============================================================================
# 注册默认策略
# ============================================================================

# 确保默认注册
TextSplitter(chunk_size=rag_config.CHUNK_SIZE)._register_strategies()

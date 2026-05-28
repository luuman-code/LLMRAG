# generation/answer_gen.py
from typing import List, Dict
from models.llm import LLMClient
from config import model_config


class AnswerGenerator:
    """Generate answers using relevant documents as context."""

    def __init__(self):
        self.llm = LLMClient()

    def generate(self, query: str, relevant_docs: List[Dict]) -> str:
        """Generate answer based on query and relevant documents.

        Args:
            query: User query.
            relevant_docs: List of dicts with 'content', 'relevance_score', 'metadata'.

        Returns:
            Generated answer string with citations.
        """
        if not relevant_docs:
            return "根据现有资料无法回答该问题。"

        context_parts = []
        for i, doc in enumerate(relevant_docs, 1):
            source = doc.get('metadata', {}).get('source', 'Unknown')
            context_parts.append(f"[{i}] 来源：{source}\n{doc['content']}")

        context = "\n\n".join(context_parts)

        prompt = f"""你是一个知识库问答助手。请仔细阅读以下参考文档，直接提取答案。

对于每个参考文档：
- 如果文档包含问题的答案，直接提取相关内容
- 代码片段、配置行、表格数据都是有效的答案来源
- 即使文档是片段，只要包含答案就使用它

参考文档：
{context}

用户问题：{query}

回答："""

        try:
            answer = self.llm.generate(prompt, model=model_config.LARGE_MODEL)
            return self._add_footer(answer, relevant_docs)
        except Exception as e:
            return f"生成回答时出错：{e}"

    def _add_footer(self, answer: str, relevant_docs: List[Dict]) -> str:
        """Add source footer to answer."""
        footer = "\n\n---\n**参考来源：**\n"
        for i, doc in enumerate(relevant_docs, 1):
            source = doc.get('metadata', {}).get('source', 'Unknown')
            footer += f"[{i}] {source}\n"
        return answer + footer

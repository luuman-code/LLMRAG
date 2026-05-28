"""
测试集生成器
读取上传的测试文档，调用 LLM 生成测试集
"""

import json
import os
import re
import requests
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from models.llm import LLMClient
from storage.document_loader import DocumentLoader
from tests.rag_info import get_test_dataset_prompt, get_focused_prompt, RAG_SYSTEM_INFO, CLOUD_LLM_CONFIG, DOCUMENT_TYPES


class TestDatasetGenerator:
    """测试集生成器"""

    def __init__(self, llm_client: LLMClient = None, use_cloud: bool = False):
        """初始化生成器

        Args:
            llm_client: LLM 客户端实例（用于本地模式）
            use_cloud: 是否使用云端 LLM
        """
        self.use_cloud = use_cloud
        if use_cloud:
            self.llm_client = None
        else:
            self.llm_client = llm_client or LLMClient()
        self.document_loader = DocumentLoader()

    def generate(
        self,
        document_path: str,
        output_dir: str = None,
        num_questions: int = 20,
        model: str = None,
        focus: str = None,
        document_type: str = None
    ) -> Dict:
        """生成测试集主入口

        Args:
            document_path: 文档路径
            output_dir: 输出目录，默认为 testRAG/datasets/
            num_questions: 生成问题数量，默认 20
            model: 使用的 LLM 模型
            focus: 专项类型 (hyde | supplement | robustness | None)
                  - None: 使用通用 Prompt
                  - hyde: 生成推理型与事实边界模糊问题
                  - supplement: 生成需要多文档拼接的问题
                  - robustness: 生成带噪声、同义词、口语化表达的问题
            document_type: 文档类型 (policy/faq/manual/report/legal)
                  - 当指定时，使用该类型的 chunk_size 和 rrf_k 配置
                  - 当为 None 时，使用文件扩展名作为文档类型

        Returns:
            包含 metadata 和 questions 的字典

        Raises:
            FileNotFoundError: 文档不存在
            ValueError: 文档格式不支持
            RuntimeError: LLM 调用失败
        """
        # 1. 读取文档内容
        document_content = self._read_document(document_path)

        if not document_content or len(document_content.strip()) < 100:
            raise ValueError(f"文档内容过短或为空: {document_path}")

        # 2. 获取文档信息
        document_ext = os.path.splitext(document_path)[1].lower()

        # 获取分块策略
        chunking_strategy = RAG_SYSTEM_INFO["chunking_strategies"].get(
            document_ext,
            "GeneralTextChunkingStrategy"
        )

        # 3. 确定文档类型和配置
        # 如果指定了 document_type，使用其配置；否则使用文件扩展名
        if document_type is not None and document_type in DOCUMENT_TYPES:
            doc_type_config = DOCUMENT_TYPES[document_type]
            effective_document_type = document_type
            chunk_size = doc_type_config["default_chunk_size"]
            rrf_k = doc_type_config["default_rrf_k"]
        else:
            # 回退到使用文件扩展名作为文档类型（向后兼容）
            effective_document_type = document_ext
            config = RAG_SYSTEM_INFO["config"]
            chunk_size = config["CHUNK_SIZE"]
            rrf_k = config["RRF_K"]

        # 4. 构建 Prompt
        if focus is None:
            prompt = get_test_dataset_prompt(
                document_path=document_path,
                document_type=effective_document_type,
                chunking_strategy=chunking_strategy,
                chunk_size=chunk_size,
                rrf_k=rrf_k,
                num_questions=num_questions,
                model=model
            )
        else:
            prompt = get_focused_prompt(
                focus=focus,
                document_path=document_path,
                document_type=effective_document_type,
                chunking_strategy=chunking_strategy,
                chunk_size=chunk_size,
                rrf_k=rrf_k,
                num_questions=num_questions,
                model=model
            )

        # 4. 添加文档内容到 prompt
        full_prompt = f"""{prompt}

## 文档内容
以下是待测试的文档内容，请仔细阅读后生成测试问题：

---
{document_content}
---

请严格按照上述格式生成 {num_questions} 个测试问题。"""

        # 5. 调用 LLM 生成
        try:
            if self.use_cloud:
                # 使用云端 LLM
                if model is None:
                    model = CLOUD_LLM_CONFIG["model"]
                response = self._call_cloud_llm(full_prompt, model)
            else:
                # 使用本地 LLM
                if model is None:
                    model = "qwen2.5:3b"
                response = self.llm_client.generate(prompt=full_prompt, model=model)
        except Exception as e:
            raise RuntimeError(f"LLM 生成失败: {e}")

        # 6. 解析 JSON 响应
        test_dataset = self._parse_response(response, document_path)

        # 7. 更新 metadata
        test_dataset["metadata"]["document_path"] = document_path
        test_dataset["metadata"]["document_type"] = effective_document_type
        test_dataset["metadata"]["chunking_strategy"] = chunking_strategy
        test_dataset["metadata"]["chunk_size"] = chunk_size
        test_dataset["metadata"]["rrf_k"] = rrf_k
        test_dataset["metadata"]["test_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        test_dataset["metadata"]["llm_model"] = model
        if focus:
            test_dataset["metadata"]["focus"] = focus
        if document_type is not None:
            test_dataset["metadata"]["document_type_category"] = document_type

        # 8. 保存到文件
        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "datasets"
            )

        os.makedirs(output_dir, exist_ok=True)

        # 使用源文档名命名测试集文件
        document_name = os.path.splitext(os.path.basename(document_path))[0]
        output_path = os.path.join(output_dir, f"{document_name}_test_set.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(test_dataset, f, ensure_ascii=False, indent=2)

        return test_dataset

    def _read_document(self, document_path: str) -> str:
        """使用 DocumentLoader 读取文档

        Args:
            document_path: 文档路径

        Returns:
            文档内容字符串

        Raises:
            FileNotFoundError: 文档不存在
            ValueError: 文档格式不支持
        """
        if not os.path.exists(document_path):
            raise FileNotFoundError(f"文档不存在: {document_path}")

        ext = os.path.splitext(document_path)[1].lower()
        if ext not in self.document_loader.supported_formats:
            raise ValueError(f"不支持的文档格式: {ext}")

        documents = self.document_loader.load(document_path)
        if not documents:
            raise ValueError(f"无法读取文档内容: {document_path}")

        return documents[0].content

    def _parse_response(self, response: str, document_path: str = None) -> Dict:
        """解析 LLM JSON 响应

        Args:
            response: LLM 响应文本
            document_path: 源文档路径（用于保存失败响应）

        Returns:
            解析后的字典

        Raises:
            ValueError: JSON 解析失败
        """
        json_text = self._extract_json(response)

        try:
            data = json.loads(json_text)

            # 验证必要字段
            if "metadata" not in data:
                data["metadata"] = {}
            if "questions" not in data:
                data["questions"] = []

            return data

        except json.JSONDecodeError as e:
            # 保存原始响应到文件以便排查
            error_file = self._save_failed_response(response, document_path)
            raise ValueError(f"JSON 解析失败: {e}\n原始响应已保存到: {error_file}\n前500字符预览:\n{response[:500]}")

    def _extract_json(self, text: str) -> str:
        """从文本中提取 JSON 块

        Args:
            text: 原始文本

        Returns:
            提取的 JSON 字符串
        """
        # 尝试提取 ```json ... ``` 块
        json_block_pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
        matches = re.findall(json_block_pattern, text)
        if matches:
            return matches[0].strip()

        # 尝试提取 { ... } 结构
        # 找到第一个 { 和最后一个 }
        start = text.find('{')
        end = text.rfind('}')

        if start != -1 and end != -1 and end > start:
            return text[start:end+1]

        # 如果都失败，返回原始文本
        return text.strip()

    def _save_failed_response(self, response: str, document_path: str = None) -> str:
        """保存解析失败的 LLM 原始响应到文件

        Args:
            response: LLM 原始响应
            document_path: 源文档路径（用于命名）

        Returns:
            保存的文件路径
        """
        error_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "failed_responses"
        )
        os.makedirs(error_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        doc_name = os.path.splitext(os.path.basename(document_path))[0] if document_path else "unknown"
        filename = f"failed_response_{doc_name}_{timestamp}.txt"
        filepath = os.path.join(error_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"=== LLM Raw Response ===\n")
            f.write(f"Document: {document_path}\n")
            f.write(f"Time: {timestamp}\n")
            f.write(f"=== Content Start ===\n")
            f.write(response)
            f.write(f"\n=== Content End ===\n")

        return filepath

    def _call_cloud_llm(self, prompt: str, model: str = None) -> str:
        """调用云端 LLM (DeepSeek)

        Args:
            prompt: 提示词
            model: 模型名称

        Returns:
            LLM 响应文本
        """
        config = CLOUD_LLM_CONFIG

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config['api_key']}",
            "x-api-key": config["api_key"],
            "anthropic-version": "2023-06-01"
        }

        payload = {
            "model": model or config["model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": config["max_tokens"],
            "temperature": config["temperature"]
        }

        try:
            response = requests.post(
                f"{config['base_url']}/v1/messages",
                json=payload,
                headers=headers,
                timeout=300
            )
            response.raise_for_status()
            result = response.json()
            # Anthropic/DeepSeek format returns content in messages[0].content
            # content is an array with elements like {"type": "text", "text": "..."} or {"type": "thinking", "thinking": "..."}
            if "content" in result:
                for item in result["content"]:
                    if item.get("type") == "text":
                        return item["text"]
            return str(result)
        except Exception as e:
            raise RuntimeError(f"云端 LLM 调用失败: {e}")

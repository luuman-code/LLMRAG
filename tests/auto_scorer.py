"""
双模式评分器
支持本地 LLM (qwen2.5:3b) 和云端 LLM 评分
"""

import json
import time
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

from models.llm import LLMClient
from tests.rag_info import get_scoring_prompt_local, get_scoring_prompt_cloud, RAG_SYSTEM_INFO


@dataclass
class ScoreResult:
    """评分结果"""
    question_id: int
    relevance: float
    efficiency: float
    answer_quality: float
    retrieval_quality: float
    relevance_reason: str = ""
    efficiency_reason: str = ""
    answer_quality_reason: str = ""
    retrieval_quality_reason: str = ""

    # === 新增：内部机制指标（可选字段）===
    hyde_accuracy: float = None  # HyDE 分类准确性 (0.0-1.0), None 表示未计算
    has_answer_precision: float = None  # has_answer 精确率
    has_answer_recall: float = None  # has_answer 召回率
    has_answer_f1: float = None  # has_answer F1
    retrieval_recall_at_3: float = None  # Top-3 召回
    retrieval_recall_at_5: float = None  # Top-5 召回
    retrieval_recall_at_8: float = None  # Top-8 召回

    @property
    def total_score(self) -> float:
        """计算总分（四个指标的平均值）"""
        return (_safe_float(self.relevance) + _safe_float(self.efficiency) +
                _safe_float(self.answer_quality) + _safe_float(self.retrieval_quality)) / 4

    @property
    def mechanism_score(self) -> float:
        """机制指标综合分（可选，用于内部机制评估）"""
        scores = []
        if self.hyde_accuracy is not None:
            scores.append(self.hyde_accuracy)
        if self.has_answer_f1 is not None:
            scores.append(self.has_answer_f1)
        if self.retrieval_recall_at_5 is not None:
            scores.append(self.retrieval_recall_at_5)
        return sum(scores) / len(scores) if scores else 0.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    """安全地将值转换为 float，处理 None 和无效值

    Args:
        value: 要转换的值
        default: 默认值

    Returns:
        转换后的 float 值
    """
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


class ConfigurableScorer:
    """双模式评分器"""

    def __init__(
        self,
        scoring_config: Dict = None,
        llm_config: Dict = None
    ):
        """初始化评分器

        Args:
            scoring_config: 评分配置（可选）
            llm_config: LLM 配置（可选）
        """
        self.scoring_config = scoring_config or {}
        self.llm_config = llm_config or {}

        # 默认本地模式配置
        self._local_mode = True
        self._model = "qwen2.5:3b"
        self._batch_size = 2  # qwen2.5:3b 一次处理太多问题会导致响应截断
        self._base_url = "http://localhost:11434"

        # 云端模式配置
        self._cloud_provider = None
        self._cloud_base_url = None
        self._cloud_api_key = None
        self._cloud_model = None

        # LLM 客户端
        self._llm_client = None

    def score(self, test_results: List[Dict]) -> List[ScoreResult]:
        """评分入口，自动选择本地/云端模式

        Args:
            test_results: 测试结果列表

        Returns:
            评分结果列表
        """
        if not test_results:
            return []

        if self._local_mode:
            return self._score_local(test_results)
        else:
            return self._score_cloud(test_results)

    def _score_local(self, test_results: List[Dict]) -> List[ScoreResult]:
        """本地 LLM 评分 - 分批处理

        Args:
            test_results: 测试结果列表

        Returns:
            评分结果列表
        """
        if self._llm_client is None:
            self._llm_client = LLMClient(base_url=self._base_url)

        all_scores = []
        total_batches = (len(test_results) + self._batch_size - 1) // self._batch_size

        for i in range(0, len(test_results), self._batch_size):
            batch = test_results[i:i + self._batch_size]
            batch_num = i // self._batch_size + 1
            batch_question_ids = [r.get("question_id", 0) for r in batch]

            print(f"[DEBUG] 批次 {batch_num}/{total_batches}: 处理问题 {batch_question_ids}")

            try:
                batch_scores = self._score_batch(batch, batch_num, total_batches)
                print(f"[DEBUG] 批次 {batch_num}: 解析得到 {len(batch_scores)} 个评分")
                all_scores.extend(batch_scores)
            except Exception as e:
                print(f"[DEBUG] 批次 {batch_num}: 抛出异常: {e}")
                # 如果批次失败，尝试逐个评分
                for test_result in batch:
                    try:
                        single_batch = [test_result]
                        single_scores = self._score_batch(single_batch, 1, 1)
                        all_scores.extend(single_scores)
                    except Exception as single_e:
                        print(f"[DEBUG] 单个问题 {test_result.get('question_id')} 评分失败: {single_e}")
                        # 单个也失败，返回零分
                        all_scores.append(ScoreResult(
                            question_id=test_result.get("question_id", 0),
                            relevance=0.0,
                            efficiency=0.0,
                            answer_quality=0.0,
                            retrieval_quality=0.0,
                            relevance_reason=f"评分失败: {e}",
                            efficiency_reason="",
                            answer_quality_reason="",
                            retrieval_quality_reason=""
                        ))

            # 批次间延迟，避免请求过快
            if batch_num < total_batches:
                time.sleep(0.5)

        print(f"[DEBUG] 总共处理 {len(all_scores)} 个评分")
        return all_scores

    def _score_cloud(self, test_results: List[Dict]) -> List[ScoreResult]:
        """云端 LLM 评分 - 一次性处理

        Args:
            test_results: 测试结果列表

        Returns:
            评分结果列表
        """
        if self._cloud_base_url is None:
            raise ValueError("云端模式未配置，请先调用 set_cloud_mode()")

        # 构建上下文
        questions_context = self._build_questions_context(test_results)
        test_results_str = self._build_test_results_str(test_results)
        dataset_metadata = self._build_dataset_metadata()

        prompt = get_scoring_prompt_cloud(
            dataset_metadata=dataset_metadata,
            questions_context=questions_context,
            test_results=test_results_str
        )

        # 调用云端 LLM
        response = self._call_cloud_llm(prompt)

        # 解析响应
        return self._parse_cloud_scores(response, test_results)

    def _score_batch(self, batch: List[Dict], batch_num: int = 1, total_batches: int = 1) -> List[ScoreResult]:
        """评分一批问题（自动分批处理）

        Args:
            batch: 一批测试结果
            batch_num: 当前批次编号
            total_batches: 总批次数量

        Returns:
            该批次的评分结果
        """
        all_scores = []

        # 如果batch大小超过_batch_size，自动分割成更小的批次
        if len(batch) > self._batch_size:
            print(f"[DEBUG] 批次 {batch_num}: 原始批次大小 {len(batch)} 超过限制 {self._batch_size}，自动分割")
            for i in range(0, len(batch), self._batch_size):
                sub_batch = batch[i:i + self._batch_size]
                sub_batch_num = (i // self._batch_size) + 1
                sub_scores = self._score_single_batch(sub_batch, batch_num, sub_batch_num)
                all_scores.extend(sub_scores)
            return all_scores
        else:
            return self._score_single_batch(batch, batch_num, 1)

    def _score_single_batch(self, batch: List[Dict], batch_num: int = 1, sub_batch_num: int = 1) -> List[ScoreResult]:
        """评分一个小批次（不分割）

        Args:
            batch: 一个测试结果批次（大小 <= _batch_size）
            batch_num: 原始批次编号
            sub_batch_num: 子批次编号

        Returns:
            该批次的评分结果
        """
        questions_context = self._build_questions_context(batch)
        test_results_str = self._build_test_results_str(batch)

        # 提取本批次的问题ID列表
        batch_question_ids = [r.get("question_id", 0) for r in batch]

        prompt = get_scoring_prompt_local(
            questions_context=questions_context,
            test_results=test_results_str,
            question_ids=batch_question_ids
        )

        print(f"[DEBUG] 批次 {batch_num}.{sub_batch_num}: 处理 {len(batch)} 个问题，提示词长度={len(prompt)}")

        response = self._llm_client.generate(prompt=prompt, model=self._model)

        print(f"[DEBUG] 批次 {batch_num}.{sub_batch_num}: LLM 响应长度={len(response)}")
        print(f"[DEBUG] 批次 {batch_num}.{sub_batch_num}: LLM 响应前300字符: {response[:300]}")

        return self._parse_scores(response, batch)

    def _build_questions_context(self, test_results: List[Dict]) -> str:
        """构建问题上下文

        Args:
            test_results: 测试结果列表

        Returns:
            格式化的上下文字符串
        """
        lines = []
        for result in test_results:
            lines.append(f"问题 {result.get('question_id', 'N/A')}: {result.get('question', '')}")
            lines.append(f"  期望答案: {result.get('expected_answer', 'N/A')}")
            lines.append(f"  关键点: {', '.join(result.get('key_points', []))}")
            lines.append("")

        return "\n".join(lines)

    def _build_test_results_str(self, test_results: List[Dict]) -> str:
        """构建测试结果字符串

        Args:
            test_results: 测试结果列表

        Returns:
            格式化的测试结果字符串
        """
        lines = []
        for result in test_results:
            lines.append(f"问题 {result.get('question_id', 'N/A')}:")
            lines.append(f"  回答: {result.get('answer', '')[:300]}...")
            lines.append(f"  来源数量: {len(result.get('sources', []))}")
            sources = result.get('sources', [])
            if sources:
                lines.append(f"  主要来源: {sources[0].get('content', '')[:100]}...")
            lines.append("")

        return "\n".join(lines)

    def _build_dataset_metadata(self) -> str:
        """构建数据集元数据

        Returns:
            元数据字符串
        """
        config = RAG_SYSTEM_INFO["config"]
        return f"""测试数据集配置:
- CHUNK_SIZE: {config['CHUNK_SIZE']}
- TOP_K_RETRIEVAL: {config['TOP_K_RETRIEVAL']}
- RRF_K: {config['RRF_K']}
- FINE_TOP_K: {config['FINE_TOP_K']}
- AUTO_HYDE_ENABLED: {config['AUTO_HYDE_ENABLED']}"""

    def _call_cloud_llm(self, prompt: str) -> str:
        """调用云端 LLM

        Args:
            prompt: 提示词

        Returns:
            LLM 响应文本
        """
        import requests

        # 根据提供商选择不同的 API 格式
        if self._cloud_provider == "DeepSeek":
            # DeepSeek Anthropic-compatible API
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._cloud_api_key}",
                "x-api-key": self._cloud_api_key,
                "anthropic-version": "2023-06-01"
            }

            payload = {
                "model": self._cloud_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4096
            }

            try:
                response = requests.post(
                    f"{self._cloud_base_url}/v1/messages",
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
        else:
            # OpenAI-compatible format
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._cloud_api_key}"
            }

            payload = {
                "model": self._cloud_model,
                "prompt": prompt,
                "stream": False
            }

            try:
                response = requests.post(
                    f"{self._cloud_base_url}/api/generate",
                    json=payload,
                    headers=headers,
                    timeout=300
                )
                response.raise_for_status()
                return response.json().get("response", "")
            except Exception as e:
                raise RuntimeError(f"云端 LLM 调用失败: {e}")

    def _parse_scores(self, response: str, test_results: List[Dict]) -> List[ScoreResult]:
        """解析评分响应

        Args:
            response: LLM 响应文本
            test_results: 对应的测试结果

        Returns:
            评分结果列表
        """
        import re

        scores = []
        expected_question_ids = {result.get("question_id", 0) for result in test_results}

        # 方法1: 尝试提取 JSON 数组，使用更健壮的方法
        # 找到所有可能的 JSON 数组开始位置
        json_arrays = []
        start_positions = [m.start() for m in re.finditer(r'\[\s*\{', response)]

        for start_pos in start_positions:
            # 从这个 { 开始，找到对应的完整数组
            # 计数大括号来确定数组范围
            brace_count = 0
            end_pos = start_pos
            in_string = False
            escape_next = False

            for i in range(start_pos, len(response)):
                char = response[i]

                if escape_next:
                    escape_next = False
                    continue

                if char == '\\' and in_string:
                    escape_next = True
                    continue

                if char == '"' and not escape_next:
                    in_string = not in_string
                    continue

                if in_string:
                    continue

                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_pos = i + 1
                        # 找到了一个完整的 JSON 对象，检查是否是数组
                        potential_json = response[start_pos:end_pos]
                        if potential_json.startswith('['):
                            json_arrays.append(potential_json)
                        break

        # 尝试解析每个找到的 JSON 数组
        for json_str in json_arrays:
            try:
                score_data_list = json.loads(json_str)
                if isinstance(score_data_list, list) and len(score_data_list) > 0:
                    # 检查这个数组是否包含我们期望的 question_id
                    parsed_ids = {item.get("question_id", 0) for item in score_data_list if isinstance(item, dict)}
                    if parsed_ids & expected_question_ids:  # 有交集
                        for score_data in score_data_list:
                            q_id = score_data.get("question_id", 0)
                            if q_id in expected_question_ids:
                                scores.append(ScoreResult(
                                    question_id=q_id,
                                    relevance=_safe_float(score_data.get("relevance")),
                                    efficiency=_safe_float(score_data.get("efficiency")),
                                    answer_quality=_safe_float(score_data.get("answer_quality")),
                                    retrieval_quality=_safe_float(score_data.get("retrieval_quality")),
                                    relevance_reason=score_data.get("relevance_reason") or "",
                                    efficiency_reason=score_data.get("efficiency_reason") or "",
                                    answer_quality_reason=score_data.get("answer_quality_reason") or "",
                                    retrieval_quality_reason=score_data.get("retrieval_quality_reason") or ""
                                ))
                        # 如果找到了所有期望的问题评分，返回
                        if len(scores) >= len(expected_question_ids):
                            return scores
            except json.JSONDecodeError:
                continue

        # 方法2: 尝试提取单个 JSON 对象 {...}
        json_obj_matches = re.finditer(r'\{[^{}]*\}', response)
        for match in json_obj_matches:
            try:
                score_data = json.loads(match.group())
                if isinstance(score_data, dict) and "question_id" in score_data:
                    q_id = score_data.get("question_id", 0)
                    if q_id in expected_question_ids:
                        scores.append(ScoreResult(
                            question_id=q_id,
                            relevance=_safe_float(score_data.get("relevance")),
                            efficiency=_safe_float(score_data.get("efficiency")),
                            answer_quality=_safe_float(score_data.get("answer_quality")),
                            retrieval_quality=_safe_float(score_data.get("retrieval_quality")),
                            relevance_reason=score_data.get("relevance_reason") or "",
                            efficiency_reason=score_data.get("efficiency_reason") or "",
                            answer_quality_reason=score_data.get("answer_quality_reason") or "",
                            retrieval_quality_reason=score_data.get("retrieval_quality_reason") or ""
                        ))
            except json.JSONDecodeError:
                continue

        # 检查是否找到了所有期望的评分
        found_ids = {s.question_id for s in scores}
        missing_ids = expected_question_ids - found_ids

        # 如果有缺失的，为它们添加零分
        for q_id in missing_ids:
            scores.append(ScoreResult(
                question_id=q_id,
                relevance=0.0,
                efficiency=0.0,
                answer_quality=0.0,
                retrieval_quality=0.0,
                relevance_reason="未找到评分或解析失败"
            ))

        # 按 question_id 排序返回
        scores.sort(key=lambda x: x.question_id)
        return scores

    def _parse_cloud_scores(
        self,
        response: str,
        test_results: List[Dict]
    ) -> List[ScoreResult]:
        """解析云端评分响应

        Args:
            response: LLM 响应文本
            test_results: 对应的测试结果

        Returns:
            评分结果列表
        """
        return self._parse_scores(response, test_results)

    def set_cloud_mode(
        self,
        provider: str,
        base_url: str,
        api_key: str,
        model: str
    ):
        """切换到云端模式

        Args:
            provider: 云服务提供商名称
            base_url: API base URL
            api_key: API 密钥
            model: 模型名称
        """
        self._local_mode = False
        self._cloud_provider = provider
        self._cloud_base_url = base_url
        self._cloud_api_key = api_key
        self._cloud_model = model

    def set_local_mode(
        self,
        model: str = "qwen2.5:3b",
        batch_size: int = 5
    ):
        """切换到本地模式

        Args:
            model: 本地模型名称
            batch_size: 批次大小
        """
        self._local_mode = True
        self._model = model
        self._batch_size = batch_size
        self._llm_client = LLMClient(base_url=self._base_url)

    @property
    def is_local_mode(self) -> bool:
        """是否本地模式"""
        return self._local_mode

    @property
    def mode_info(self) -> Dict[str, Any]:
        """当前模式信息"""
        if self._local_mode:
            return {
                "mode": "local",
                "model": self._model,
                "batch_size": self._batch_size
            }
        else:
            return {
                "mode": "cloud",
                "provider": self._cloud_provider,
                "model": self._cloud_model
            }

"""
黄金测试集管理器
用于管理经过人工审核标注的黄金测试集，支持半自动化流程。
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


class GoldenDatasetManager:
    """黄金测试集管理器

    管理经过人工审核标注的测试问题，支持以下功能：
    - 保存已审核的测试问题到专项目录
    - 获取黄金测试集
    - 导出/导入黄金测试集
    - 列出所有黄金测试集
    """

    # 黄金测试集根目录
    GOLDEN_ROOT_DIR = os.path.join(
        os.path.dirname(__file__),
        "..",
        "testRAG",
        "golden_datasets"
    )

    # 专项测试集子目录
    SUB_DIRS = {
        "hyde": "hyde_specialized",
        "supplement": "supplement_specialized",
        "robustness": "robustness_specialized"
    }

    # 元数据文件名
    METADATA_FILE = "metadata.json"

    def __init__(self):
        """初始化黄金测试集管理器"""
        self._ensure_directories()

    def _ensure_directories(self):
        """确保必要的目录结构存在"""
        os.makedirs(self.GOLDEN_ROOT_DIR, exist_ok=True)
        for sub_dir in self.SUB_DIRS.values():
            path = os.path.join(self.GOLDEN_ROOT_DIR, sub_dir)
            os.makedirs(path, exist_ok=True)

    def _get_sub_dir(self, focus: str) -> str:
        """获取 focus 类型对应的子目录"""
        return os.path.join(self.GOLDEN_ROOT_DIR, self.SUB_DIRS.get(focus, "hyde_specialized"))

    def _load_metadata(self, focus: str) -> Dict:
        """加载指定 focus 的元数据"""
        metadata_path = os.path.join(self._get_sub_dir(focus), self.METADATA_FILE)
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"datasets": [], "total_questions": 0, "last_updated": ""}

    def _save_metadata(self, focus: str, metadata: Dict):
        """保存指定 focus 的元数据"""
        metadata_path = os.path.join(self._get_sub_dir(focus), self.METADATA_FILE)
        metadata["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def save_approved(
        self,
        questions: List[Dict],
        focus: str,
        dataset_name: str = None
    ) -> str:
        """保存已审核通过的问题到黄金测试集

        Args:
            questions: 已审核通过的问题列表
            focus: 专项类型 (hyde | supplement | robustness)
            dataset_name: 数据集名称，默认使用时间戳

        Returns:
            保存的文件路径
        """
        if not questions:
            raise ValueError("问题列表为空")

        if focus not in self.SUB_DIRS:
            raise ValueError(f"Invalid focus type: {focus}. Expected one of: {list(self.SUB_DIRS.keys())}")

        if dataset_name is None:
            dataset_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 构建问题数据
        approved_questions = []
        for q in questions:
            # 确保状态为 approved
            q_copy = q.copy()
            if "status" not in q_copy:
                q_copy["status"] = "approved"
            if "audit_info" not in q_copy:
                q_copy["audit_info"] = {
                    "audited_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "notes": ""
                }
            approved_questions.append(q_copy)

        # 保存到文件
        sub_dir = self._get_sub_dir(focus)
        output_path = os.path.join(sub_dir, f"{dataset_name}.json")

        data = {
            "metadata": {
                "focus": focus,
                "dataset_name": dataset_name,
                "num_questions": len(approved_questions),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            "questions": approved_questions
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # 更新元数据索引
        metadata = self._load_metadata(focus)
        metadata["datasets"].append({
            "name": dataset_name,
            "file": f"{dataset_name}.json",
            "num_questions": len(approved_questions),
            "created_at": data["metadata"]["created_at"]
        })
        metadata["total_questions"] = sum(d["num_questions"] for d in metadata["datasets"])
        self._save_metadata(focus, metadata)

        return output_path

    def get_golden_dataset(self, focus: str) -> Dict:
        """获取指定 focus 的黄金测试集

        Args:
            focus: 专项类型 (hyde | supplement | robustness | None)
                  如果为 None，返回所有专项的合并数据集

        Returns:
            包含 metadata 和 questions 的字典
        """
        if focus is None:
            # 返回所有专项的合并数据
            all_questions = []
            all_metadata = {
                "focus": "all",
                "sources": [],
                "total_questions": 0
            }

            for f in self.SUB_DIRS.keys():
                metadata = self._load_metadata(f)
                for dataset_info in metadata.get("datasets", []):
                    file_path = os.path.join(self._get_sub_dir(f), dataset_info["file"])
                    if os.path.exists(file_path):
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            all_questions.extend(data.get("questions", []))
                            all_metadata["sources"].append({
                                "focus": f,
                                "dataset_name": dataset_info["name"],
                                "num_questions": len(data.get("questions", []))
                            })

            all_metadata["total_questions"] = len(all_questions)
            return {
                "metadata": all_metadata,
                "questions": all_questions
            }
        else:
            # 返回指定 focus 的数据
            if focus not in self.SUB_DIRS:
                raise ValueError(f"Invalid focus type: {focus}")

            all_questions = []
            sub_dir = self._get_sub_dir(focus)

            for filename in os.listdir(sub_dir):
                if filename.endswith(".json") and filename != self.METADATA_FILE:
                    file_path = os.path.join(sub_dir, filename)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        all_questions.extend(data.get("questions", []))

            return {
                "metadata": {
                    "focus": focus,
                    "total_questions": len(all_questions)
                },
                "questions": all_questions
            }

    def export_golden_dataset(
        self,
        focus: str = None,
        output_path: str = None
    ) -> Dict:
        """导出黄金测试集

        Args:
            focus: 专项类型，为 None 时导出所有
            output_path: 导出文件路径，为 None 时自动生成

        Returns:
            导出的数据字典
        """
        dataset = self.get_golden_dataset(focus)

        if output_path is None:
            focus_str = focus if focus else "all"
            output_path = os.path.join(
                self.GOLDEN_ROOT_DIR,
                f"golden_dataset_{focus_str}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

        dataset["export_path"] = output_path
        return dataset

    def import_golden_dataset(self, file_path: str) -> Dict:
        """导入黄金测试集

        Args:
            file_path: 导入文件路径

        Returns:
            导入的数据字典
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 验证数据结构
        if "metadata" not in data or "questions" not in data:
            raise ValueError("Invalid golden dataset format: missing metadata or questions")

        focus = data["metadata"].get("focus", "hyde")
        if focus == "all":
            # 多个 focus 的数据，按 question 中的 focus 字段分别保存
            by_focus = {}
            for q in data["questions"]:
                q_focus = q.get("focus", "hyde")
                if q_focus not in by_focus:
                    by_focus[q_focus] = []
                by_focus[q_focus].append(q)

            for f, questions in by_focus.items():
                self.save_approved(questions, f)

            return {"imported": len(data["questions"]), "by_focus": by_focus.keys()}
        else:
            # 单个 focus 的数据
            dataset_name = data["metadata"].get("dataset_name", datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.save_approved(data["questions"], focus, dataset_name)
            return {"imported": len(data["questions"]), "focus": focus}

    def list_golden_datasets(self) -> List[Dict]:
        """列出所有黄金测试集

        Returns:
            黄金测试集信息列表
        """
        result = []

        for focus in self.SUB_DIRS.keys():
            metadata = self._load_metadata(focus)
            result.append({
                "focus": focus,
                "datasets": metadata.get("datasets", []),
                "total_questions": metadata.get("total_questions", 0),
                "last_updated": metadata.get("last_updated", "")
            })

        return result

    def get_question_status(
        self,
        question: Dict,
        focus: str = None
    ) -> str:
        """获取问题的审核状态

        Args:
            question: 问题字典
            focus: 专项类型

        Returns:
            状态字符串 (pending | approved | rejected)
        """
        return question.get("status", "pending")

    def update_question_status(
        self,
        question: Dict,
        status: str,
        auditor: str = "system",
        notes: str = ""
    ) -> Dict:
        """更新问题状态

        Args:
            question: 问题字典
            status: 新状态 (pending | approved | rejected)
            auditor: 审核人
            notes: 审核备注

        Returns:
            更新后的问题字典
        """
        if status not in ("pending", "approved", "rejected"):
            raise ValueError(f"Invalid status: {status}")

        question["status"] = status
        question["audit_info"] = {
            "auditor": auditor,
            "audited_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "notes": notes
        }

        return question

    def filter_questions(
        self,
        questions: List[Dict],
        status: str = None,
        category: str = None,
        difficulty: str = None,
        focus: str = None
    ) -> List[Dict]:
        """筛选问题

        Args:
            questions: 问题列表
            status: 按状态筛选 (pending | approved | rejected)
            category: 按类别筛选
            difficulty: 按难度筛选
            focus: 按专项类型筛选

        Returns:
            筛选后的问题列表
        """
        result = questions

        if status:
            result = [q for q in result if q.get("status") == status]
        if category:
            result = [q for q in result if q.get("category") == category]
        if difficulty:
            result = [q for q in result if q.get("difficulty") == difficulty]
        if focus:
            result = [q for q in result if q.get("focus") == focus]

        return result


# 全局单例
_golden_dataset_manager = None


def get_golden_manager() -> GoldenDatasetManager:
    """获取黄金测试集管理器单例"""
    global _golden_dataset_manager
    if _golden_dataset_manager is None:
        _golden_dataset_manager = GoldenDatasetManager()
    return _golden_dataset_manager
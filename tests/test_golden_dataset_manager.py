"""
测试黄金测试集管理器
"""

import unittest
import os
import json
import tempfile
import shutil
from datetime import datetime

# 设置测试环境
os.environ["TESTING"] = "1"


class TestGoldenDatasetManager(unittest.TestCase):
    """测试 GoldenDatasetManager 类"""

    def setUp(self):
        """设置测试环境"""
        # 创建临时目录用于测试
        self.test_dir = tempfile.mkdtemp()
        self.original_root = None

        # 临时替换 GOLDEN_ROOT_DIR
        from tests import golden_dataset_manager
        self.original_root = golden_dataset_manager.GoldenDatasetManager.GOLDEN_ROOT_DIR
        golden_dataset_manager.GoldenDatasetManager.GOLDEN_ROOT_DIR = self.test_dir

        # 重新初始化管理器
        self.manager = golden_dataset_manager.GoldenDatasetManager()

    def tearDown(self):
        """清理测试环境"""
        # 恢复原始路径
        if self.original_root:
            from tests import golden_dataset_manager
            golden_dataset_manager.GoldenDatasetManager.GOLDEN_ROOT_DIR = self.original_root

        # 清理临时目录
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_save_approved(self):
        """测试保存已审核问题"""
        questions = [
            {
                "question_id": 1,
                "question": "测试问题1",
                "category": "basic_info",
                "difficulty": "easy",
                "expected_hyde_trigger": False,
                "expected_supplement_trigger": False,
                "status": "approved"
            },
            {
                "question_id": 2,
                "question": "测试问题2",
                "category": "advanced",
                "difficulty": "hard",
                "expected_hyde_trigger": True,
                "expected_supplement_trigger": True,
                "status": "approved"
            }
        ]

        path = self.manager.save_approved(questions, "hyde", "test_dataset")
        self.assertTrue(os.path.exists(path))

        # 验证保存的内容
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.assertEqual(len(data["questions"]), 2)
            self.assertEqual(data["metadata"]["focus"], "hyde")

    def test_get_golden_dataset(self):
        """测试获取黄金测试集"""
        # 先保存一些问题
        questions = [
            {
                "question_id": 1,
                "question": "测试问题",
                "category": "basic_info",
                "difficulty": "easy",
                "status": "approved"
            }
        ]
        self.manager.save_approved(questions, "hyde", "test_get")

        # 获取数据
        dataset = self.manager.get_golden_dataset("hyde")
        self.assertIn("questions", dataset)
        self.assertEqual(len(dataset["questions"]), 1)

    def test_export_import_golden_dataset(self):
        """测试导出导入功能"""
        from tests import golden_dataset_manager

        questions = [
            {
                "question_id": 1,
                "question": "导出测试",
                "category": "basic_info",
                "difficulty": "easy",
                "status": "approved"
            }
        ]

        # 保存并导出
        self.manager.save_approved(questions, "hyde", "export_test")
        export_path = os.path.join(self.test_dir, "export.json")
        self.manager.export_golden_dataset("hyde", export_path)

        self.assertTrue(os.path.exists(export_path))

        # 创建新管理器并导入
        new_manager = golden_dataset_manager.GoldenDatasetManager()
        golden_dataset_manager.GoldenDatasetManager.GOLDEN_ROOT_DIR = self.test_dir

        result = new_manager.import_golden_dataset(export_path)
        self.assertEqual(result["imported"], 1)

    def test_list_golden_datasets(self):
        """测试列出所有黄金测试集"""
        questions = [
            {
                "question_id": 1,
                "question": "列表测试",
                "category": "basic_info",
                "difficulty": "easy",
                "status": "approved"
            }
        ]
        self.manager.save_approved(questions, "hyde", "list_test")

        datasets = self.manager.list_golden_datasets()
        self.assertIsInstance(datasets, list)
        self.assertTrue(len(datasets) > 0)


class TestFocusedPrompts(unittest.TestCase):
    """测试专项 Prompt 生成"""

    def test_hyde_focus_prompt(self):
        """测试 HyDE 专项 Prompt"""
        from tests.rag_info import get_focused_prompt

        prompt = get_focused_prompt(
            focus="hyde",
            document_path="/test/doc.pdf",
            document_type=".pdf",
            chunking_strategy="PDFChunkingStrategy",
            num_questions=10,
            model="deepseek-v4-flash"
        )

        self.assertIn("HyDE", prompt)
        self.assertIn("推理", prompt)

    def test_supplement_focus_prompt(self):
        """测试 Supplement 专项 Prompt"""
        from tests.rag_info import get_focused_prompt

        prompt = get_focused_prompt(
            focus="supplement",
            document_path="/test/doc.pdf",
            document_type=".pdf",
            chunking_strategy="PDFChunkingStrategy",
            num_questions=10,
            model="deepseek-v4-flash"
        )

        self.assertIn("补充检索", prompt)

    def test_robustness_focus_prompt(self):
        """测试 Robustness 专项 Prompt"""
        from tests.rag_info import get_focused_prompt

        prompt = get_focused_prompt(
            focus="robustness",
            document_path="/test/doc.pdf",
            document_type=".pdf",
            chunking_strategy="PDFChunkingStrategy",
            num_questions=10,
            model="deepseek-v4-flash"
        )

        self.assertIn("鲁棒性", prompt)

    def test_invalid_focus_raises(self):
        """测试无效 focus 类型抛出异常"""
        from tests.rag_info import get_focused_prompt

        with self.assertRaises(ValueError):
            get_focused_prompt(
                focus="invalid",
                document_path="/test/doc.pdf",
                document_type=".pdf",
                chunking_strategy="PDFChunkingStrategy",
                num_questions=10
            )


class TestDatasetGeneratorFocus(unittest.TestCase):
    """测试 TestDatasetGenerator 的 focus 参数"""

    def test_generate_with_hyde_focus(self):
        """验证 HyDE 专项生成方法签名"""
        from tests.test_dataset_generator import TestDatasetGenerator
        import inspect

        sig = inspect.signature(TestDatasetGenerator.generate)
        params = list(sig.parameters.keys())

        self.assertIn("focus", params)

    def test_generate_focus_param_default(self):
        """验证 focus 参数默认值为 None"""
        from tests.test_dataset_generator import TestDatasetGenerator
        import inspect

        sig = inspect.signature(TestDatasetGenerator.generate)
        focus_param = sig.parameters["focus"]

        self.assertIsNone(focus_param.default)


if __name__ == "__main__":
    unittest.main()
"""
测试脚本2: 测试_parse_scores()是否能够正确解析LLM返回的JSON评分结果

这个脚本测试：
1. _parse_scores()方法能否正确解析各种格式的JSON响应
2. 测试边界情况：正常JSON、嵌套JSON、混杂文本的JSON等
"""

import json
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.auto_scorer import ConfigurableScorer, ScoreResult


def load_test_results(results_path: str) -> list:
    """加载测试结果"""
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('test_results', [])


def test_parse_scores_with_synthetic_responses():
    """使用合成数据测试_parse_scores方法"""

    print("=" * 60)
    print("测试 _parse_scores() 方法 - 合成JSON响应")
    print("=" * 60)

    # 创建评分器实例
    scorer = ConfigurableScorer()

    # 准备测试数据
    test_results = [
        {
            "question_id": 1,
            "question": "问题1",
            "expected_answer": "答案1",
            "key_points": ["要点1", "要点2"]
        },
        {
            "question_id": 2,
            "question": "问题2",
            "expected_answer": "答案2",
            "key_points": ["要点3", "要点4"]
        },
        {
            "question_id": 3,
            "question": "问题3",
            "expected_answer": "答案3",
            "key_points": ["要点5", "要点6"]
        }
    ]

    test_cases = [
        {
            "name": "标准JSON数组",
            "response": '''[
    {"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由1", "efficiency_reason": "理由2", "answer_quality_reason": "理由3", "retrieval_quality_reason": "理由4"},
    {"question_id": 2, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由5", "efficiency_reason": "理由6", "answer_quality_reason": "理由7", "retrieval_quality_reason": "理由8"},
    {"question_id": 3, "relevance": 7.0, "efficiency": 7.0, "answer_quality": 7.5, "retrieval_quality": 8.0, "relevance_reason": "理由9", "efficiency_reason": "理由10", "answer_quality_reason": "理由11", "retrieval_quality_reason": "理由12"}
]'''
        },
        {
            "name": "JSON数组前有前缀文字",
            "response": '''以下是评分结果：
[
    {"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由1", "efficiency_reason": "理由2", "answer_quality_reason": "理由3", "retrieval_quality_reason": "理由4"},
    {"question_id": 2, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由5", "efficiency_reason": "理由6", "answer_quality_reason": "理由7", "retrieval_quality_reason": "理由8"}
]'''
        },
        {
            "name": "JSON数组后有后缀文字",
            "response": '''[
    {"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由1", "efficiency_reason": "理由2", "answer_quality_reason": "理由3", "retrieval_quality_reason": "理由4"},
    {"question_id": 2, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由5", "efficiency_reason": "理由6", "answer_quality_reason": "理由7", "retrieval_quality_reason": "理由8"}
]
以上是评分结果，请确认。'''
        },
        {
            "name": "JSON数组被包裹在其他JSON中",
            "response": '''{"status": "success", "scores": [
    {"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由1", "efficiency_reason": "理由2", "answer_quality_reason": "理由3", "retrieval_quality_reason": "理由4"},
    {"question_id": 2, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由5", "efficiency_reason": "理由6", "answer_quality_reason": "理由7", "retrieval_quality_reason": "理由8"}
]}'''
        },
        {
            "name": "只有部分question_id的JSON",
            "response": '''[
    {"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由1", "efficiency_reason": "理由2", "answer_quality_reason": "理由3", "retrieval_quality_reason": "理由4"}
]'''
        },
        {
            "name": "包含嵌套数组的响应",
            "response": '''评分结果如下：
[
    {"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由1", "efficiency_reason": "理由2", "answer_quality_reason": "理由3", "retrieval_quality_reason": "理由4"},
    {"question_id": 2, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由5", "efficiency_reason": "理由6", "answer_quality_reason": "理由7", "retrieval_quality_reason": "理由8"}
]
其中第一题得分较高。'''
        },
        {
            "name": "包含多余空行的JSON",
            "response": '''[
    {"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由1", "efficiency_reason": "理由2", "answer_quality_reason": "理由3", "retrieval_quality_reason": "理由4"},


    {"question_id": 2, "relevance": 6.0, "efficiency": 8.0, "answer_quality": 7.0, "retrieval_quality": 7.5, "relevance_reason": "理由5", "efficiency_reason": "理由6", "answer_quality_reason": "理由7", "retrieval_quality_reason": "理由8"}

]'''
        }
    ]

    all_passed = True
    for tc in test_cases:
        print(f"\n测试用例: {tc['name']}")
        print(f"-" * 40)

        # 创建简化版测试结果（只包含question_id）
        simple_test_results = [{"question_id": i+1} for i in range(3)]

        try:
            scores = scorer._parse_scores(tc["response"], simple_test_results)

            # 检查是否解析出了正确数量的评分
            expected_ids = {1, 2, 3}
            parsed_ids = {s.question_id for s in scores}

            if parsed_ids == expected_ids:
                print(f"  ✓ 解析成功: 找到所有3个问题的评分")
                for s in scores:
                    print(f"    问题 {s.question_id}: relevance={s.relevance}, efficiency={s.efficiency}")
            else:
                missing = expected_ids - parsed_ids
                extra = parsed_ids - expected_ids
                print(f"  ✗ 解析不完整")
                print(f"    期望: {expected_ids}")
                print(f"    解析: {parsed_ids}")
                if missing:
                    print(f"    缺失: {missing}")
                if extra:
                    print(f"    多余: {extra}")
                all_passed = False

        except Exception as e:
            print(f"  ✗ 解析异常: {e}")
            all_passed = False

    print(f"\n{'=' * 60}")
    print(f"合成数据测试: {'全部通过' if all_passed else '存在失败'}")
    print(f"{'=' * 60}")

    return all_passed


def test_parse_scores_with_real_responses(response_path: str = None):
    """使用真实LLM响应测试_parse_scores方法"""

    print("\n" + "=" * 60)
    print("测试 _parse_scores() 方法 - 真实LLM响应")
    print("=" * 60)

    # 加载测试结果
    if response_path is None:
        response_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\batch_llm_test_results.json"

    if not os.path.exists(response_path):
        print(f"  跳过: 文件不存在 {response_path}")
        return None

    with open(response_path, 'r', encoding='utf-8') as f:
        llm_test_data = json.load(f)

    # 创建评分器实例
    scorer = ConfigurableScorer()

    # 加载原始测试结果
    test_results_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\test_results_20260509_164606.json"
    test_results = load_test_results(test_results_path)

    all_passed = True
    batch_results = []

    for batch_info in llm_test_data.get("batches", []):
        batch_num = batch_info["batch_num"]
        question_ids = batch_info["question_ids"]
        response = batch_info.get("llm_response", "")

        print(f"\n批次 {batch_num}: 问题 {question_ids}")
        print(f"-" * 40)

        if not response:
            print(f"  ✗ 无LLM响应")
            batch_results.append({
                "batch_num": batch_num,
                "question_ids": question_ids,
                "status": "no_response"
            })
            all_passed = False
            continue

        # 获取对应的测试结果
        batch_test_results = [tr for tr in test_results if tr["question_id"] in question_ids]

        try:
            scores = scorer._parse_scores(response, batch_test_results)
            parsed_ids = {s.question_id for s in scores}
            expected_ids = set(question_ids)

            if parsed_ids == expected_ids:
                print(f"  ✓ 解析成功: 找到所有{len(question_ids)}个问题的评分")
                for s in scores:
                    print(f"    问题 {s.question_id}: relevance={s.relevance}, efficiency={s.efficiency}, total={s.total_score:.2f}")
                batch_results.append({
                    "batch_num": batch_num,
                    "question_ids": question_ids,
                    "status": "success",
                    "scores": [(s.question_id, s.total_score) for s in scores]
                })
            else:
                missing = expected_ids - parsed_ids
                extra = parsed_ids - expected_ids
                print(f"  ✗ 解析不完整")
                print(f"    期望: {expected_ids}")
                print(f"    解析: {parsed_ids}")
                if missing:
                    print(f"    缺失: {missing}")
                if extra:
                    print(f"    多余: {extra}")

                # 显示解析出的评分（即使是部分的）
                for s in scores:
                    if s.question_id in parsed_ids:
                        print(f"    问题 {s.question_id}: relevance={s.relevance}, efficiency={s.efficiency}")

                batch_results.append({
                    "batch_num": batch_num,
                    "question_ids": question_ids,
                    "status": "partial",
                    "parsed_ids": list(parsed_ids),
                    "missing_ids": list(missing)
                })
                all_passed = False

        except Exception as e:
            print(f"  ✗ 解析异常: {e}")
            batch_results.append({
                "batch_num": batch_num,
                "question_ids": question_ids,
                "status": "error",
                "error": str(e)
            })
            all_passed = False

    print(f"\n{'=' * 60}")
    print(f"真实响应测试: {'全部通过' if all_passed else '存在失败'}")
    print(f"{'=' * 60}")

    # 保存测试结果
    output_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\parse_scores_test_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "test_type": "parse_scores_real_responses",
            "passed": all_passed,
            "batch_results": batch_results
        }, f, ensure_ascii=False, indent=2)
    print(f"测试结果已保存到: {output_path}")

    return batch_results


def main():
    # 1. 测试合成JSON响应
    synthetic_passed = test_parse_scores_with_synthetic_responses()

    # 2. 测试真实LLM响应
    real_results = test_parse_scores_with_real_responses()

    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    print(f"合成JSON响应测试: {'通过' if synthetic_passed else '失败'}")
    print(f"真实LLM响应测试: {'完成' if real_results is not None else '跳过'}")

    return synthetic_passed and (real_results is not None)


if __name__ == "__main__":
    main()

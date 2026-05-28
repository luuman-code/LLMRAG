"""
测试脚本1: 测试每批问题是否能够正确生成提示词并且LLM是否能够返回正确的JSON评分结果

这个脚本测试：
1. 提示词是否正确生成
2. LLM是否能够对每一批问题都返回正确的JSON评分结果
"""

import json
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.llm import LLMClient
from tests.rag_info import get_scoring_prompt_local, RAG_SYSTEM_INFO


def load_test_results(results_path: str) -> list:
    """加载测试结果"""
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('test_results', [])


def build_questions_context(test_results: list) -> str:
    """构建问题上下文"""
    lines = []
    for result in test_results:
        lines.append(f"问题 {result.get('question_id', 'N/A')}: {result.get('question', '')}")
        lines.append(f"  期望答案: {result.get('expected_answer', 'N/A')}")
        lines.append(f"  关键点: {', '.join(result.get('key_points', []))}")
        lines.append("")
    return "\n".join(lines)


def build_test_results_str(test_results: list) -> str:
    """构建测试结果字符串"""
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


def test_batch_prompt_and_llm(
    test_results: list,
    batch_size: int = 5,
    model: str = "qwen2.5:3b",
    base_url: str = "http://localhost:11434"
) -> dict:
    """测试每批问题的提示词生成和LLM响应

    Args:
        test_results: 测试结果列表
        batch_size: 批次大小
        model: 模型名称
        base_url: LLM服务地址

    Returns:
        测试结果字典，包含每批的详细信息
    """
    llm_client = LLMClient(base_url=base_url)
    total_batches = (len(test_results) + batch_size - 1) // batch_size

    results = {
        "total_questions": len(test_results),
        "batch_size": batch_size,
        "total_batches": total_batches,
        "batches": []
    }

    for i in range(0, len(test_results), batch_size):
        batch = test_results[i:i + batch_size]
        batch_num = i // batch_size + 1
        batch_question_ids = [r.get("question_id", 0) for r in batch]

        print(f"\n{'='*60}")
        print(f"批次 {batch_num}/{total_batches}: 处理问题 {batch_question_ids}")
        print(f"{'='*60}")

        # 构建提示词
        questions_context = build_questions_context(batch)
        test_results_str = build_test_results_str(batch)
        batch_header = f"【批次 {batch_num}/{total_batches}】本批次包含以下 {len(batch)} 个问题，请为每个问题评分并返回对应的 question_id：\n"

        prompt = get_scoring_prompt_local(
            questions_context=batch_header + questions_context,
            test_results=test_results_str
        )

        print(f"[批次 {batch_num}] 提示词长度: {len(prompt)} 字符")
        print(f"[批次 {batch_num}] 提示词前500字符:\n{prompt[:500]}")

        batch_info = {
            "batch_num": batch_num,
            "question_ids": batch_question_ids,
            "prompt_length": len(prompt),
            "prompt_preview": prompt[:500],
            "llm_response": None,
            "llm_response_length": 0,
            "llm_response_preview": "",
            "has_json_array": False,
            "error": None
        }

        try:
            # 调用LLM
            response = llm_client.generate(prompt=prompt, model=model)
            batch_info["llm_response"] = response
            batch_info["llm_response_length"] = len(response)
            batch_info["llm_response_preview"] = response[:500]

            print(f"[批次 {batch_num}] LLM响应长度: {len(response)} 字符")
            print(f"[批次 {batch_num}] LLM响应前500字符:\n{response[:500]}")

            # 检查是否包含JSON数组
            import re
            json_array_pattern = r'\[\s*\{'
            has_json = bool(re.search(json_array_pattern, response))
            batch_info["has_json_array"] = has_json
            print(f"[批次 {batch_num}] 是否包含JSON数组: {has_json}")

            if not has_json:
                batch_info["error"] = "LLM响应不包含JSON数组"

        except Exception as e:
            batch_info["error"] = str(e)
            print(f"[批次 {batch_num}] LLM调用失败: {e}")

        results["batches"].append(batch_info)

    # 总结
    print(f"\n{'='*60}")
    print("测试总结")
    print(f"{'='*60}")
    print(f"总问题数: {results['total_questions']}")
    print(f"批次大小: {results['batch_size']}")
    print(f"总批次数: {results['total_batches']}")

    successful_batches = sum(1 for b in results["batches"] if b["llm_response"] and b["has_json_array"])
    print(f"成功批次数(含有效JSON): {successful_batches}/{total_batches}")

    for b in results["batches"]:
        status = "✓" if (b["llm_response"] and b["has_json_array"]) else "✗"
        print(f"  批次 {b['batch_num']}: {status} 问题 {b['question_ids']}")
        if b["error"]:
            print(f"    错误: {b['error']}")

    return results


def main():
    # 测试结果文件路径
    results_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\test_results_20260509_164606.json"

    print(f"加载测试结果: {results_path}")
    test_results = load_test_results(results_path)
    print(f"加载了 {len(test_results)} 个测试结果")

    # 运行测试
    results = test_batch_prompt_and_llm(
        test_results=test_results,
        batch_size=5,
        model="qwen2.5:3b",
        base_url="http://localhost:11434"
    )

    # 保存结果
    output_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\batch_llm_test_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n测试结果已保存到: {output_path}")

    return results


if __name__ == "__main__":
    main()

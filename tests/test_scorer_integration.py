"""
测试脚本3: 集合测试 - 测试LLM是否能够正确对每一批问题都返回正确JSON评分结果
并且能够被_parse_scores()正确解析

这个脚本测试完整的评分流程：
1. 分批处理测试结果
2. 每批调用LLM获取评分响应
3. 使用_parse_scores()解析响应
4. 汇总并验证所有评分结果
"""

import json
import os
import sys
import time

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.llm import LLMClient
from tests.rag_info import get_scoring_prompt_local, RAG_SYSTEM_INFO
from tests.auto_scorer import ConfigurableScorer, ScoreResult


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


def run_integration_test(
    results_path: str,
    batch_size: int = 5,
    model: str = "qwen2.5:3b",
    base_url: str = "http://localhost:11434"
) -> dict:
    """运行完整的集成测试

    Args:
        results_path: 测试结果文件路径
        batch_size: 批次大小
        model: 模型名称
        base_url: LLM服务地址

    Returns:
        测试结果字典
    """
    print("=" * 60)
    print("集合测试: LLM评分 + 解析完整流程")
    print("=" * 60)

    # 加载测试结果
    print(f"\n加载测试结果: {results_path}")
    test_results = load_test_results(results_path)
    print(f"加载了 {len(test_results)} 个测试结果")

    # 创建LLM客户端和评分器
    llm_client = LLMClient(base_url=base_url)
    scorer = ConfigurableScorer()

    total_batches = (len(test_results) + batch_size - 1) // batch_size
    all_scores = []

    batch_summary = []

    for i in range(0, len(test_results), batch_size):
        batch = test_results[i:i + batch_size]
        batch_num = i // batch_size + 1
        batch_question_ids = [r.get("question_id", 0) for r in batch]

        print(f"\n{'='*60}")
        print(f"批次 {batch_num}/{total_batches}: 处理问题 {batch_question_ids}")
        print(f"{'='*60}")

        batch_info = {
            "batch_num": batch_num,
            "question_ids": batch_question_ids,
            "llm_call_success": False,
            "parse_success": False,
            "scores_found": [],
            "scores_expected": batch_question_ids,
            "error": None,
            "llm_response_length": 0,
            "llm_response_preview": ""
        }

        # 1. 构建提示词
        questions_context = build_questions_context(batch)
        test_results_str = build_test_results_str(batch)

        prompt = get_scoring_prompt_local(
            questions_context=questions_context,
            test_results=test_results_str,
            question_ids=batch_question_ids
        )

        print(f"[批次 {batch_num}] 提示词长度: {len(prompt)} 字符")

        # 2. 调用LLM
        try:
            print(f"[批次 {batch_num}] 调用LLM...")
            response = llm_client.generate(prompt=prompt, model=model)
            batch_info["llm_call_success"] = True
            batch_info["llm_response_length"] = len(response)
            batch_info["llm_response_preview"] = response[:300]

            print(f"[批次 {batch_num}] LLM响应长度: {len(response)} 字符")
            print(f"[批次 {batch_num}] LLM响应预览:\n{response[:300]}...")

        except Exception as e:
            batch_info["error"] = f"LLM调用失败: {e}"
            print(f"[批次 {batch_num}] LLM调用失败: {e}")
            batch_summary.append(batch_info)
            continue

        # 3. 解析响应
        try:
            print(f"[批次 {batch_num}] 解析评分结果...")
            scores = scorer._parse_scores(response, batch)

            batch_info["scores_found"] = [s.question_id for s in scores]

            # 检查是否找到了所有期望的评分
            expected_set = set(batch_question_ids)
            found_set = {s.question_id for s in scores}

            if found_set == expected_set:
                batch_info["parse_success"] = True
                print(f"[批次 {batch_num}] ✓ 解析成功: 找到所有{len(batch_question_ids)}个评分")
                for s in scores:
                    print(f"  问题 {s.question_id}: relevance={s.relevance}, efficiency={s.efficiency}, "
                          f"answer_quality={s.answer_quality}, retrieval_quality={s.retrieval_quality}, "
                          f"total={s.total_score:.2f}")
                all_scores.extend(scores)
            else:
                missing = expected_set - found_set
                extra = found_set - expected_set
                print(f"[批次 {batch_num}] ✗ 解析不完整")
                print(f"  期望: {expected_set}")
                print(f"  找到: {found_set}")
                if missing:
                    print(f"  缺失: {missing}")
                if extra:
                    print(f"  多余: {extra}")
                # 仍然添加解析出的评分
                all_scores.extend(scores)

        except Exception as e:
            batch_info["error"] = f"解析失败: {e}"
            print(f"[批次 {batch_num}] 解析失败: {e}")

        batch_summary.append(batch_info)

        # 批次间延迟
        if batch_num < total_batches:
            time.sleep(0.5)

    # 总结
    print(f"\n{'='*60}")
    print("测试总结")
    print(f"{'='*60}")

    total_expected = len(test_results)
    total_found = len(all_scores)
    total_unique = len({s.question_id for s in all_scores})

    print(f"总问题数: {total_expected}")
    print(f"总评分数: {total_found}")
    print(f"唯一评分数: {total_unique}")

    successful_batches = sum(1 for b in batch_summary if b["parse_success"])
    print(f"成功批次数: {successful_batches}/{total_batches}")

    print("\n各批次详情:")
    for b in batch_summary:
        status_icon = "✓" if b["parse_success"] else "✗"
        print(f"  批次 {b['batch_num']}: {status_icon} 问题 {b['question_ids']}")
        print(f"    LLM调用: {'成功' if b['llm_call_success'] else '失败'}")
        print(f"    解析: {'成功' if b['parse_success'] else '失败'}")
        print(f"    找到评分: {b['scores_found']}")
        if b['error']:
            print(f"    错误: {b['error']}")

    # 检查是否有重复的question_id
    id_counts = {}
    for s in all_scores:
        id_counts[s.question_id] = id_counts.get(s.question_id, 0) + 1

    duplicates = {k: v for k, v in id_counts.items() if v > 1}
    if duplicates:
        print(f"\n警告: 发现重复的question_id:")
        for k, v in duplicates.items():
            print(f"  问题 {k}: 出现 {v} 次")

    # 构建最终结果
    result = {
        "total_questions": total_expected,
        "total_scores": total_found,
        "unique_scores": total_unique,
        "batch_size": batch_size,
        "total_batches": total_batches,
        "successful_batches": successful_batches,
        "batch_summary": batch_summary,
        "scores": [
            {
                "question_id": s.question_id,
                "relevance": s.relevance,
                "efficiency": s.efficiency,
                "answer_quality": s.answer_quality,
                "retrieval_quality": s.retrieval_quality,
                "total_score": s.total_score,
                "relevance_reason": s.relevance_reason
            }
            for s in all_scores
        ],
        "duplicates": duplicates if duplicates else None,
        "success": total_unique == total_expected and successful_batches == total_batches
    }

    return result


def main():
    # 测试结果文件路径
    results_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\test_results_20260509_164606.json"

    # 运行集成测试
    result = run_integration_test(
        results_path=results_path,
        batch_size=5,
        model="qwen2.5:3b",
        base_url="http://localhost:11434"
    )

    # 保存结果
    output_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\integration_test_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n测试结果已保存到: {output_path}")

    # 最终判定
    if result["success"]:
        print("\n" + "=" * 60)
        print("集成测试结果: 全部通过 ✓")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("集成测试结果: 存在问题 ✗")
        print(f"  - 期望评分数: {result['total_questions']}")
        print(f"  - 实际评分数: {result['unique_scores']}")
        print(f"  - 成功批次: {result['successful_batches']}/{result['total_batches']}")
        print("=" * 60)

    return result


if __name__ == "__main__":
    main()

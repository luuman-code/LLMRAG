"""
测试脚本: 优化本地LLM的prompt

目标：让LLM能够正确返回对应批次的问题ID（而不是总是返回1-5）

测试不同的prompt变体，找出最优方案。
"""

import json
import os
import sys
import time
from typing import List, Dict, Any

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.llm import LLMClient
from tests.rag_info import RAG_SYSTEM_INFO


# ============================================================
# Prompt 变体定义
# ============================================================

PROMPT_VARIANTS = {
    "variant_1": {
        "name": "原始版本（添加批次上下文）",
        "description": "在提示词开头添加批次信息，明确列出本批次的问题ID",
        "template": """你是一个专业的 RAG 系统评估专家。请对以下测试结果进行评分。

## 评分指标（每项 10 分制）

### 1. relevance (相关性)
- 评估回答与问题的相关程度
- 是否直接回应了用户的问题
- 是否包含了问题所需的关键信息

### 2. efficiency (效率)
- 评估 RAG 检索效率：是否用最少的检索步骤获得正确答案
- 评估回答效率：是否简洁明了地回答问题

### 3. answer_quality (答案质量)
- 答案的准确性、完整性和条理性
- 是否避免了幻觉（hallucination）
- 语言表达是否清晰专业

### 4. retrieval_quality (检索质量)
- 检索到的文档是否真正相关
- 来源信息是否完整、准确
- 是否有冗余或无关的检索结果

## 本批次评分任务
【重要】本批次需要评分的问题ID是: {question_ids}
请务必为每个问题返回正确的question_id，不要随意编造ID。

## 测试问题与期望答案
{questions_context}

## RAG 系统实际输出
{test_results}

## 【重要】输出格式要求
你必须且只能输出一个 JSON 数组，不要包含任何其他文字。
每个问题的评分必须使用正确的question_id（来自本批次的问题ID列表）。
[
    {{"question_id": {first_id}, "relevance": 8.0, ...}},
    {{"question_id": {second_id}, "relevance": 6.0, ...}}
]"""
    },

    "variant_2": {
        "name": "增强版（ID映射表）",
        "description": "在prompt中添加问题ID与问题的映射表，强制LLM按映射评分",
        "template": """你是一个专业的 RAG 系统评估专家。请对以下测试结果进行评分。

## 评分指标（每项 10 分制）

### 1. relevance (相关性) - 评估回答与问题的相关程度
### 2. efficiency (效率) - 评估 RAG 检索和回答效率
### 3. answer_quality (答案质量) - 答案的准确性、完整性
### 4. retrieval_quality (检索质量) - 检索结果的相关性

## 【强制要求】问题ID映射表
你必须严格按照以下映射表为每个问题评分：
{question_id_mapping}

## 测试问题与期望答案
{questions_context}

## RAG 系统实际输出
{test_results}

## 【重要】输出格式要求
你必须且只能输出一个 JSON 数组，不要包含任何其他文字。
[
    {{"question_id": 1, "relevance": 8.0, ...}},
    {{"question_id": 2, "relevance": 6.0, ...}}
]

注意：返回的question_id必须与映射表中的ID一致！"""
    },

    "variant_3": {
        "name": "简化版（只给一个问题）",
        "description": "每批只评分一个问题，减少LLM的认知负担",
        "template": """你是一个 RAG 系统评估专家。请为以下测试结果评分。

## 评分指标（每项 10 分制）
- relevance: 相关性
- efficiency: 效率
- answer_quality: 答案质量
- retrieval_quality: 检索质量

## 当前评分的问题
问题ID: {question_id}
问题: {question}
期望答案: {expected_answer}
关键点: {key_points}

## RAG系统回答
回答: {answer}
来源: {sources}

## 输出格式（只输出JSON）
{{"question_id": {question_id}, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "...", "efficiency_reason": "...", "answer_quality_reason": "...", "retrieval_quality_reason": "..."}}"""
    },

    "variant_4": {
        "name": "强化ID约束版",
        "description": "使用更强烈的约束语言，明确禁止返回错误的question_id",
        "template": """你是一个专业的 RAG 系统评估专家。请严格按照要求为每个问题评分。

## 本批次必须评分的问题ID: {question_ids_str}
【禁止】不要返回除了 {question_ids_str} 以外的其他question_id！
【强制】每个问题的question_id必须与上面列表中的ID一一对应！

## 评分指标（每项 10 分制）
1. relevance - 回答与问题的相关程度
2. efficiency - 检索和回答效率
3. answer_quality - 答案质量
4. retrieval_quality - 检索质量

## 测试问题与期望答案
{questions_context}

## RAG 系统实际输出
{test_results}

## 输出要求
- 必须输出JSON数组格式
- question_id必须使用本批次列表中的ID: {question_ids_str}
- 不要添加任何解释性文字

{json_example}"""
    },

    "variant_5": {
        "name": "结构化输出版",
        "description": "使用更结构化的方式呈现问题，让LLM更容易理解ID对应关系",
        "template": """你是一个专业的 RAG 系统评估专家。

## 你的任务
为以下【同一批次】的问题进行评分。

## 本批次问题列表
{question_list}

## 评分标准（每项10分）
- relevance: 回答与问题的相关程度
- efficiency: 检索和回答效率
- answer_quality: 答案质量
- retrieval_quality: 检索质量

## RAG 系统输出
{test_results}

## 输出格式
【重要】你必须返回一个JSON数组，其中每个元素的question_id必须来自本批次的问题列表{question_ids_str}

示例格式：
[
    {{"question_id": 6, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, ...}},
    {{"question_id": 7, "relevance": 6.0, ...}}
]

【禁止】不要返回question_id为1,2,3,4,5的结果！"""
    }
}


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


def build_question_list(test_results: list) -> str:
    """构建结构化的问题列表"""
    lines = []
    for i, result in enumerate(test_results):
        lines.append(f"[{i+1}] question_id = {result.get('question_id', 'N/A')}")
        lines.append(f"    问题: {result.get('question', '')}")
        lines.append(f"    期望答案: {result.get('expected_answer', 'N/A')}")
        lines.append("")
    return "\n".join(lines)


def build_question_id_mapping(test_results: list) -> str:
    """构建问题ID映射表"""
    lines = []
    for result in test_results:
        qid = result.get('question_id', 'N/A')
        q = result.get('question', '')[:50]
        lines.append(f"  - question_id={qid}: \"{q}...\"")
    return "\n".join(lines)


def generate_prompt_variant_1(batch: list, batch_num: int, total_batches: int) -> str:
    """生成变体1的prompt"""
    qids = [r.get("question_id", 0) for r in batch]
    questions_context = build_questions_context(batch)
    test_results_str = build_test_results_str(batch)

    template = PROMPT_VARIANTS["variant_1"]["template"]
    return template.format(
        question_ids=qids,
        questions_context=questions_context,
        test_results=test_results_str,
        first_id=qids[0] if qids else 1,
        second_id=qids[1] if len(qids) > 1 else 2
    )


def generate_prompt_variant_2(batch: list, batch_num: int, total_batches: int) -> str:
    """生成变体2的prompt"""
    mapping = build_question_id_mapping(batch)
    questions_context = build_questions_context(batch)
    test_results_str = build_test_results_str(batch)

    template = PROMPT_VARIANTS["variant_2"]["template"]
    return template.format(
        question_id_mapping=mapping,
        questions_context=questions_context,
        test_results=test_results_str
    )


def generate_prompt_variant_3_single(result: dict) -> str:
    """生成变体3的prompt（单问题版本）"""
    template = PROMPT_VARIANTS["variant_3"]["template"]
    return template.format(
        question_id=result.get("question_id", 0),
        question=result.get("question", ""),
        expected_answer=result.get("expected_answer", ""),
        key_points=", ".join(result.get("key_points", [])),
        answer=result.get("answer", "")[:300],
        sources=", ".join([s.get("content", "")[:50] for s in result.get("sources", [])[:2]])
    )


def generate_prompt_variant_4(batch: list, batch_num: int, total_batches: int) -> str:
    """生成变体4的prompt"""
    qids = [r.get("question_id", 0) for r in batch]
    qids_str = ", ".join(str(q) for q in qids)
    questions_context = build_questions_context(batch)
    test_results_str = build_test_results_str(batch)

    template = PROMPT_VARIANTS["variant_4"]["template"]
    json_example = f'[\n    {{"question_id": {qids[0]}, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "...", "efficiency_reason": "...", "answer_quality_reason": "...", "retrieval_quality_reason": "..."}}\n]'

    return template.format(
        question_ids=qids,
        question_ids_str=qids_str,
        questions_context=questions_context,
        test_results=test_results_str,
        json_example=json_example
    )


def generate_prompt_variant_5(batch: list, batch_num: int, total_batches: int) -> str:
    """生成变体5的prompt"""
    qids = [r.get("question_id", 0) for r in batch]
    qids_str = ", ".join(str(q) for q in qids)
    question_list = build_question_list(batch)
    test_results_str = build_test_results_str(batch)

    template = PROMPT_VARIANTS["variant_5"]["template"]
    return template.format(
        question_list=question_list,
        question_ids_str=qids_str,
        test_results=test_results_str
    )


def parse_json_response(response: str, verbose: bool = False) -> list:
    """尝试解析JSON响应

    Args:
        response: LLM响应文本
        verbose: 是否打印详细解析信息

    Returns:
        解析出的评分列表
    """
    import re

    # 尝试多种解析策略
    all_items = []

    # 策略1: 找JSON数组
    json_arrays = []
    start_positions = [m.start() for m in re.finditer(r'\[\s*\{', response)]

    for start_pos in start_positions:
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
                    potential_json = response[start_pos:end_pos]
                    if potential_json.startswith('['):
                        json_arrays.append(potential_json)
                    break

    if verbose:
        print(f"  [解析] 找到 {len(json_arrays)} 个JSON数组候选")

    for json_str in json_arrays:
        try:
            data = json.loads(json_str)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "question_id" in item:
                        # 标准化字段名
                        normalized_item = {
                            "question_id": item.get("question_id"),
                            "relevance": item.get("relevance", item.get("accuracy", 0)),
                            "efficiency": item.get("efficiency", item.get("completeness", item.get("score", 0))),
                            "answer_quality": item.get("answer_quality", item.get("quality", 0)),
                            "retrieval_quality": item.get("retrieval_quality", item.get("retrieval", 0)),
                            "relevance_reason": item.get("relevance_reason", item.get("reason", "")),
                            "efficiency_reason": item.get("efficiency_reason", ""),
                            "answer_quality_reason": item.get("answer_quality_reason", ""),
                            "retrieval_quality_reason": item.get("retrieval_quality_reason", "")
                        }
                        all_items.append(normalized_item)
                if verbose:
                    print(f"  [解析] 从JSON数组解析出 {len(data)} 个条目")
            elif isinstance(data, dict) and "question_id" in data:
                all_items.append(data)
        except json.JSONDecodeError as e:
            if verbose:
                print(f"  [解析] JSON解析失败: {e}")
            continue

    # 策略2: 直接用正则找所有 {..."question_id": 数字...} 模式
    json_obj_pattern = r'\{[^{}]*"question_id"\s*:\s*(\d+)[^{}]*\}'
    for match in re.finditer(json_obj_pattern, response):
        try:
            obj_str = match.group()
            # 尝试完整匹配这个对象
            full_match = re.search(r'\{[^{}]*"question_id"\s*:\s*(\d+)[^{}]*\}', obj_str)
            if full_match:
                # 提取question_id
                qid_match = re.search(r'"question_id"\s*:\s*(\d+)', obj_str)
                if qid_match:
                    qid = int(qid_match.group(1))
                    # 提取其他字段
                    relevance_match = re.search(r'"relevance"\s*:\s*([0-9.]+)', obj_str)
                    efficiency_match = re.search(r'"efficiency"\s*:\s*([0-9.]+)', obj_str)
                    answer_quality_match = re.search(r'"answer_quality"\s*:\s*([0-9.]+)', obj_str)
                    retrieval_quality_match = re.search(r'"retrieval_quality"\s*:\s*([0-9.]+)', obj_str)

                    item = {
                        "question_id": qid,
                        "relevance": float(relevance_match.group(1)) if relevance_match else 0,
                        "efficiency": float(efficiency_match.group(1)) if efficiency_match else 0,
                        "answer_quality": float(answer_quality_match.group(1)) if answer_quality_match else 0,
                        "retrieval_quality": float(retrieval_quality_match.group(1)) if retrieval_quality_match else 0,
                        "relevance_reason": "",
                        "efficiency_reason": "",
                        "answer_quality_reason": "",
                        "retrieval_quality_reason": ""
                    }
                    all_items.append(item)
                    if verbose:
                        print(f"  [解析] 正则匹配到 question_id={qid}")
        except:
            continue

    # 去重（根据question_id）
    seen = set()
    unique_items = []
    for item in all_items:
        qid = item["question_id"]
        if qid not in seen:
            seen.add(qid)
            unique_items.append(item)

    if verbose:
        print(f"  [解析] 最终解析出 {len(unique_items)} 个唯一评分")

    return unique_items


def test_variant(
    variant_name: str,
    variant_func,
    test_results: list,
    batch_size: int = 5,
    model: str = "qwen2.5:3b",
    base_url: str = "http://localhost:11434",
    single_question_mode: bool = False
) -> Dict[str, Any]:
    """测试某个prompt变体

    Args:
        variant_name: 变体名称
        variant_func: 生成prompt的函数
        test_results: 测试结果列表
        batch_size: 批次大小
        model: 模型名称
        base_url: LLM服务地址
        single_question_mode: 是否为单问题模式

    Returns:
        测试结果
    """
    print(f"\n{'='*60}")
    print(f"测试变体: {variant_name}")
    print(f"{'='*60}")

    llm_client = LLMClient(base_url=base_url)
    total_batches = (len(test_results) + batch_size - 1) // batch_size

    all_parsed = []
    batch_results = []

    for i in range(0, len(test_results), batch_size):
        batch = test_results[i:i + batch_size]
        batch_num = i // batch_size + 1
        batch_question_ids = set(r.get("question_id", 0) for r in batch)

        print(f"\n批次 {batch_num}/{total_batches}: 问题 {list(batch_question_ids)}")

        if single_question_mode:
            # 单问题模式：每个问题单独评分
            for result in batch:
                prompt = variant_func(result)

                try:
                    response = llm_client.generate(prompt=prompt, model=model)
                    parsed = parse_json_response(response)

                    if parsed:
                        all_parsed.extend(parsed)
                        for p in parsed:
                            qid = p.get("question_id", 0)
                            print(f"  问题 {qid}: relevance={p.get('relevance', 0)}")
                    else:
                        print(f"  问题 {result.get('question_id')}: 解析失败")

                    time.sleep(0.3)
                except Exception as e:
                    print(f"  LLM调用失败: {e}")
        else:
            # 批量模式
            prompt = variant_func(batch, batch_num, total_batches)
            print(f"  提示词长度: {len(prompt)}")

            try:
                response = llm_client.generate(prompt=prompt, model=model)
                print(f"  LLM响应长度: {len(response)}")
                print(f"  LLM响应预览:\n{response[:500]}...")

                parsed = parse_json_response(response, verbose=True)

                if parsed:
                    # 检查parsed中的question_id是否与期望匹配
                    parsed_ids = set(p.get("question_id", 0) for p in parsed)
                    matched = parsed_ids & batch_question_ids
                    missing = batch_question_ids - parsed_ids

                    print(f"  解析出 {len(parsed)} 个评分")
                    print(f"  期望ID: {batch_question_ids}")
                    print(f"  解析ID: {parsed_ids}")
                    print(f"  匹配: {matched}")
                    print(f"  缺失: {missing if missing else '无'}")

                    all_parsed.extend(parsed)

                    batch_results.append({
                        "batch_num": batch_num,
                        "expected_ids": list(batch_question_ids),
                        "parsed_ids": list(parsed_ids),
                        "matched_ids": list(matched),
                        "missing_ids": list(missing),
                        "success": len(matched) == len(batch_question_ids)
                    })
                else:
                    print(f"  解析失败")
                    batch_results.append({
                        "batch_num": batch_num,
                        "expected_ids": list(batch_question_ids),
                        "parsed_ids": [],
                        "success": False
                    })

            except Exception as e:
                print(f"  LLM调用失败: {e}")
                batch_results.append({
                    "batch_num": batch_num,
                    "expected_ids": list(batch_question_ids),
                    "parsed_ids": [],
                    "error": str(e),
                    "success": False
                })

        time.sleep(0.5)

    # 总结
    successful_batches = sum(1 for b in batch_results if b.get("success", False))
    print(f"\n{'='*40}")
    print(f"变体 {variant_name} 总结:")
    print(f"  总批次数: {total_batches}")
    print(f"  成功批次: {successful_batches}/{total_batches}")

    return {
        "variant_name": variant_name,
        "total_batches": total_batches,
        "successful_batches": successful_batches,
        "success_rate": successful_batches / total_batches if total_batches > 0 else 0,
        "batch_results": batch_results,
        "all_parsed_count": len(all_parsed)
    }


def run_optimization_tests():
    """运行所有变体的优化测试"""
    # 加载测试结果
    results_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\test_results_20260509_164606.json"
    print(f"加载测试结果: {results_path}")
    test_results = load_test_results(results_path)
    print(f"加载了 {len(test_results)} 个测试结果")

    # 只取后10个问题进行测试（批次2和3）
    test_subset = test_results[5:15]  # 问题6-15
    print(f"使用测试子集: 问题 {[r.get('question_id') for r in test_subset]}")

    all_results = []

    # 测试变体1
    result1 = test_variant(
        "variant_1",
        generate_prompt_variant_1,
        test_subset,
        batch_size=5
    )
    all_results.append(result1)

    # 测试变体2
    result2 = test_variant(
        "variant_2",
        generate_prompt_variant_2,
        test_subset,
        batch_size=5
    )
    all_results.append(result2)

    # 测试变体3（单问题模式）
    result3 = test_variant(
        "variant_3 (单问题)",
        generate_prompt_variant_3_single,
        test_subset,
        batch_size=5,
        single_question_mode=True
    )
    all_results.append(result3)

    # 测试变体4
    result4 = test_variant(
        "variant_4",
        generate_prompt_variant_4,
        test_subset,
        batch_size=5
    )
    all_results.append(result4)

    # 测试变体5
    result5 = test_variant(
        "variant_5",
        generate_prompt_variant_5,
        test_subset,
        batch_size=5
    )
    all_results.append(result5)

    # 输出最终排名
    print("\n" + "=" * 60)
    print("优化测试结果排名")
    print("=" * 60)

    sorted_results = sorted(all_results, key=lambda x: x["success_rate"], reverse=True)

    for i, r in enumerate(sorted_results, 1):
        status = "✓" if r["success_rate"] > 0 else "✗"
        print(f"{i}. {status} {r['variant_name']}: {r['success_rate']*100:.1f}% "
              f"({r['successful_batches']}/{r['total_batches']} 批次)")

    # 保存结果
    output_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\prompt_optimization_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "test_info": {
                "test_results_path": results_path,
                "test_subset": [r.get('question_id') for r in test_subset],
                "batch_size": 5
            },
            "variant_results": all_results,
            "ranking": [
                {
                    "rank": i+1,
                    "variant_name": r["variant_name"],
                    "success_rate": r["success_rate"],
                    "successful_batches": r["successful_batches"],
                    "total_batches": r["total_batches"]
                }
                for i, r in enumerate(sorted_results)
            ]
        }, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")

    # 返回最优变体
    if sorted_results and sorted_results[0]["success_rate"] > 0:
        return sorted_results[0]["variant_name"]
    else:
        return None


def main():
    best_variant = run_optimization_tests()

    if best_variant:
        print(f"\n最优变体: {best_variant}")
    else:
        print("\n所有变体都未能解决问题ID错误的问题")

    return best_variant


if __name__ == "__main__":
    main()

# tests/test_fine_ranker_batch.py
"""
测试脚本：验证 fine_ranker.py 的批量 Listwise 排序效果
"""
import time
from typing import List, Dict

# 添加项目路径
import sys
sys.path.insert(0, 'C:/Users/LWB/Desktop/LLMRAG')

from retrieval.fine_ranker import FineRanker


def load_test_documents():
    """加载测试文档"""
    test_docs = [
        {
            "content": "RedBook是一个开源的分布式文档数据库系统，支持海量数据存储和高并发查询。",
            "metadata": {"source": "doc1"}
        },
        {
            "content": "项目介绍：RedBook采用P2P架构，实现去中心化数据管理。",
            "metadata": {"source": "doc2"}
        },
        {
            "content": "RedBook项目的技术栈包括Rust、Go和Python，主要用于数据同步场景。",
            "metadata": {"source": "doc3"}
        },
        {
            "content": "天气真好，今天是晴天。",
            "metadata": {"source": "doc4"}
        },
        {
            "content": "RedBook是一个怎样的项目？它的主要特点是什么？",
            "metadata": {"source": "doc5"}
        },
        {
            "content": "项目代码仓库地址：https://github.com/example/redbook",
            "metadata": {"source": "doc6"}
        },
        {
            "content": "RedBook支持ACID事务特性，保证数据一致性。",
            "metadata": {"source": "doc7"}
        },
        {
            "content": "晚餐吃什么好？推荐火锅。",
            "metadata": {"source": "doc8"}
        },
    ]
    return test_docs


def run_fine_ranker_test():
    """运行 fine_ranker 测试"""
    print("\n" + "="*70)
    print("fine_ranker.py 批量 Listwise 排序测试")
    print("="*70)

    test_queries = [
        "RedBook是一个怎样的项目？",
        "RedBook的技术特点是什么？",
    ]

    documents = load_test_documents()
    print(f"\n测试文档数量: {len(documents)}")

    fine_ranker = FineRanker()

    for query in test_queries:
        print(f"\n{'='*70}")
        print(f"查询: {query}")
        print(f"{'='*70}")

        start_time = time.time()
        results = fine_ranker.rank(query, documents)
        elapsed_time = time.time() - start_time

        print(f"\n耗时: {elapsed_time:.2f}秒")
        print(f"\n排序结果:")
        for i, r in enumerate(results, 1):
            score = r.get('relevance_score', 'N/A')
            answer = r.get('has_answer', 'N/A')
            content_preview = r['content'][:50] + "..."
            print(f"  {i}. [分数:{score:.1f}] [答案:{answer}] {content_preview}")


if __name__ == "__main__":
    run_fine_ranker_test()

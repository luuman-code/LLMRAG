"""
End-to-End Test Script for RAGPipeline Strategy Architecture

This script tests the complete flow of the modular RAG pipeline architecture,
verifying that all strategy interfaces are compatible and the pipeline works correctly.
"""

import sys
import os
import time

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from unittest.mock import Mock, MagicMock, patch


# ============================================================
# Mock Classes for Testing (since external dependencies may not be available)
# ============================================================

class MockLLM:
    """Mock LLM client for testing."""
    def generate(self, prompt: str, model: str = None) -> str:
        # Return simple mock responses based on prompt content
        if "类型" in prompt or "reasoning" in prompt.lower():
            return "推理类" if "推理" in prompt else "事实类"
        elif "改写" in prompt:
            return "原始问题\n重写变体1\n重写变体2"
        elif "相关性" in prompt or "排序" in prompt:
            return "1,2,3,4"
        elif "文档" in prompt and "Y" in prompt:
            return "文档1: Y\n文档2: N"
        elif "回答" in prompt:
            return "这是基于上下文的答案。"
        elif "hypothetical" in prompt.lower() or "Hypothetical" in prompt:
            return "这是一个假设性文档，包含了回答问题所需的信息。"
        return "Mock response"


class MockVectorStore:
    """Mock vector store for testing."""
    def __init__(self):
        self.documents = [
            {
                "content": "链表是一种基本的数据结构，由一系列节点组成，每个节点包含数据和指向下一个节点的指针。",
                "metadata": {"source": "数据结构教材", "chunk_id": "chunk_0"},
                "embedding": [0.1] * 768
            },
            {
                "content": "数组是连续内存存储的数据结构，支持随机访问但插入删除效率低。",
                "metadata": {"source": "数据结构教材", "chunk_id": "chunk_1"},
                "embedding": [0.2] * 768
            },
            {
                "content": "栈是一种后进先出(LIFO)的数据结构，常用于函数调用栈和表达式求值。",
                "metadata": {"source": "数据结构教材", "chunk_id": "chunk_2"},
                "embedding": [0.3] * 768
            },
            {
                "content": "队列是一种先进先出(FIFO)的数据结构，常用于任务调度和缓冲。",
                "metadata": {"source": "数据结构教材", "chunk_id": "chunk_3"},
                "embedding": [0.4] * 768
            },
        ]

    def search(self, query: str, top_k: int = 5):
        return self.documents[:top_k]

    def search_bm25(self, query: str, top_k: int = 5):
        return self.documents[:top_k]

    def add_documents(self, documents: List[str], metadatas: List[dict]):
        pass

    def delete_collection(self):
        pass


class MockReranker:
    """Mock reranker for testing."""
    def rerank(self, query: str, documents: List[str], top_k: int = 5):
        # Return mock reranked indices and scores
        return [(i, 1.0 - i * 0.1) for i in range(min(top_k, len(documents)))]


# ============================================================
# Strategy Interface Tests
# ============================================================

def test_hyde_interface():
    """Test HyDE Strategy Interface."""
    print("\n" + "="*60)
    print("Testing HyDE Strategy Interface")
    print("="*60)

    # Import the actual implementation
    from retrieval.hyde import HyDE

    hyde = HyDE()

    # Test classify_query_type
    query_factual = "什么是链表的基本定义？"
    query_reasoning = "为什么链表比数组更适合频繁插入删除的场景？"

    type_factual = hyde.classify_query_type(query_factual)
    type_reasoning = hyde.classify_query_type(query_reasoning)

    print(f"  [OK] classify_query_type('{query_factual[:20]}...') = '{type_factual}'")
    print(f"  [OK] classify_query_type('{query_reasoning[:20]}...') = '{type_reasoning}'")
    assert type_factual in ("reasoning", "factual"), f"Expected 'reasoning' or 'factual', got '{type_factual}'"
    assert type_reasoning in ("reasoning", "factual"), f"Expected 'reasoning' or 'factual', got '{type_reasoning}'"

    # Test generate_hypothetical_doc
    doc = hyde.generate_hypothetical_doc(query_factual)
    print(f"  [OK] generate_hypothetical_doc() returned {len(doc)} chars")
    assert isinstance(doc, str), f"Expected str, got {type(doc)}"
    assert len(doc) > 0, "generate_hypothetical_doc returned empty string"

    print("\n  ✓ HyDE Interface Tests PASSED")
    return True


def test_query_rewrite_interface():
    """Test Query Rewrite Strategy Interface."""
    print("\n" + "="*60)
    print("Testing Query Rewrite Strategy Interface")
    print("="*60)

    from retrieval.query_rewrite import QueryRewrite

    rewriter = QueryRewrite()

    query = "链表和数组有什么区别？"
    variants = rewriter.rewrite(query)

    print(f"  [OK] rewrite('{query}') returned {len(variants)} variants")
    print(f"  [OK] Variants: {variants[:3]}")

    # Verify interface contract: must include original query
    assert isinstance(variants, list), f"Expected list, got {type(variants)}"
    assert query in variants, f"Original query not in variants: {variants}"

    print("\n  ✓ Query Rewrite Interface Tests PASSED")
    return True


def test_retrieval_interface():
    """Test Retrieval Strategy Interface."""
    print("\n" + "="*60)
    print("Testing Retrieval Strategy Interface")
    print("="*60)

    from retrieval.multi_retriever import MultiRetriever

    vector_store = MockVectorStore()
    retriever = MultiRetriever(vector_store)

    queries = ["链表", "数据结构"]
    results = retriever.retrieve(queries, top_k=4)

    print(f"  [OK] retrieve({queries}, top_k=4) returned {len(results)} results")

    # Verify interface contract
    for i, r in enumerate(results):
        assert 'content' in r, f"Result {i} missing 'content' key"
        assert 'metadata' in r, f"Result {i} missing 'metadata' key"
        assert 'rrf_score' in r, f"Result {i} missing 'rrf_score' key"
        print(f"  [OK] Result {i}: content_len={len(r['content'])}, rrf_score={r['rrf_score']:.4f}")

    print("\n  ✓ Retrieval Interface Tests PASSED")
    return True


def test_coarse_ranker_interface():
    """Test Coarse Ranking Strategy Interface."""
    print("\n" + "="*60)
    print("Testing Coarse Ranking Strategy Interface")
    print("="*60)

    from retrieval.coarse_ranker import CoarseRanker

    vector_store = MockVectorStore()
    ranker = CoarseRanker(vector_store)

    query = "什么是链表？"
    candidates = [
        {"content": "链表是一种数据结构", "metadata": {}, "rrf_score": 0.5},
        {"content": "数组是连续内存", "metadata": {}, "rrf_score": 0.3},
    ]

    ranked = ranker.rank(query, candidates, top_k=2)

    print(f"  [OK] rank() returned {len(ranked)} results")
    assert isinstance(ranked, list), f"Expected list, got {type(ranked)}"

    for i, (doc, score) in enumerate(ranked):
        assert isinstance(doc, dict), f"Expected dict, got {type(doc)}"
        assert isinstance(score, float), f"Expected float score, got {type(score)}"
        print(f"  [OK] Rank {i}: doc_len={len(doc['content'])}, score={score:.4f}")

    print("\n  ✓ Coarse Ranking Interface Tests PASSED")
    return True


def test_fine_ranker_interface():
    """Test Fine Ranking Strategy Interface."""
    print("\n" + "="*60)
    print("Testing Fine Ranking Strategy Interface")
    print("="*60)

    from retrieval.fine_ranker import FineRanker

    ranker = FineRanker()

    query = "链表有什么优点？"
    documents = [
        {"content": "链表支持高效的插入和删除操作", "metadata": {"source": "doc1"}},
        {"content": "数组访问速度快", "metadata": {"source": "doc2"}},
    ]

    ranked = ranker.rank(query, documents)

    print(f"  [OK] rank() returned {len(ranked)} results")
    assert isinstance(ranked, list), f"Expected list, got {type(ranked)}"

    for i, doc in enumerate(ranked):
        assert 'content' in doc, f"Doc {i} missing 'content'"
        assert 'metadata' in doc, f"Doc {i} missing 'metadata'"
        assert 'relevance_score' in doc, f"Doc {i} missing 'relevance_score'"
        assert 'has_answer' in doc, f"Doc {i} missing 'has_answer'"
        assert 'reasoning' in doc, f"Doc {i} missing 'reasoning'"
        print(f"  [OK] Doc {i}: score={doc['relevance_score']}, has_answer={doc['has_answer']}")

    print("\n  ✓ Fine Ranking Interface Tests PASSED")
    return True


def test_supplement_interface():
    """Test Supplement Strategy Interface."""
    print("\n" + "="*60)
    print("Testing Supplement Strategy Interface")
    print("="*60)

    from retrieval.supplement import SupplementRetriever

    supplement = SupplementRetriever()

    results_with_answer = [
        {"content": "链表插入操作只需要改变指针", "relevance_score": 2.5, "has_answer": "Y"},
    ]
    results_without_answer = [
        {"content": "链表是一种数据结构", "relevance_score": 1.0, "has_answer": "N"},
    ]

    should_retrieve_yes = supplement.should_retrieve(results_with_answer)
    should_retrieve_no = supplement.should_retrieve(results_without_answer)

    print(f"  [OK] should_retrieve(with_answer) = {should_retrieve_yes}")
    print(f"  [OK] should_retrieve(without_answer) = {should_retrieve_no}")
    assert isinstance(should_retrieve_yes, bool), f"Expected bool, got {type(should_retrieve_yes)}"

    expanded = supplement.expand_query("链表", results_without_answer)
    print(f"  [OK] expand_query() = '{expanded[:50]}...'")
    assert isinstance(expanded, str), f"Expected str, got {type(expanded)}"

    print("\n  ✓ Supplement Interface Tests PASSED")
    return True


def test_generation_interface():
    """Test Generation Strategy Interface."""
    print("\n" + "="*60)
    print("Testing Generation Strategy Interface")
    print("="*60)

    from generation.answer_gen import AnswerGenerator

    generator = AnswerGenerator()

    query = "链表有什么优点？"
    relevant_docs = [
        {
            "content": "链表插入和删除操作效率高，只需要改变指针指向",
            "metadata": {"source": "数据结构教材"},
            "relevance_score": 2.5,
            "has_answer": "Y"
        },
        {
            "content": "链表不需要连续的内存空间，可以动态分配",
            "metadata": {"source": "数据结构教材"},
            "relevance_score": 2.0,
            "has_answer": "Y"
        },
    ]

    answer = generator.generate(query, relevant_docs)

    print(f"  [OK] generate() returned {len(answer)} chars")
    print(f"  [OK] Answer preview: {answer[:100]}...")
    assert isinstance(answer, str), f"Expected str, got {type(answer)}"
    assert len(answer) > 0, "generate returned empty string"

    print("\n  ✓ Generation Interface Tests PASSED")
    return True


# ============================================================
# Pipeline Flow Tests
# ============================================================

def test_pipeline_flow_data_compatibility():
    """Test that each stage's output matches the next stage's input requirements."""
    print("\n" + "="*60)
    print("Testing Pipeline Flow Data Compatibility")
    print("="*60)

    from retrieval.query_rewrite import QueryRewrite
    from retrieval.multi_retriever import MultiRetriever
    from retrieval.coarse_ranker import CoarseRanker
    from retrieval.fine_ranker import FineRanker
    from retrieval.supplement import SupplementRetriever
    from generation.answer_gen import AnswerGenerator

    # Initialize components
    vector_store = MockVectorStore()
    query_rewrite = QueryRewrite()
    retrieval = MultiRetriever(vector_store)
    coarse_ranker = CoarseRanker(vector_store)
    fine_ranker = FineRanker()
    supplement = SupplementRetriever()
    generator = AnswerGenerator()

    question = "链表和数组的区别是什么？"

    # Stage 1: Query Rewrite -> must output List[str]
    print("\n  [Stage 1] Query Rewrite")
    queries = query_rewrite.rewrite(question)
    assert isinstance(queries, list), f"QueryRewrite.rewrite() must return list, got {type(queries)}"
    assert question in queries, "QueryRewrite output must include original query"
    print(f"    ✓ Output: List[str] with {len(queries)} queries, includes original")

    # Stage 2: Retrieval -> must output List[dict] with content, metadata, rrf_score
    print("\n  [Stage 2] Retrieval")
    candidates = retrieval.retrieve(queries, top_k=4)
    assert isinstance(candidates, list), f"Retrieval.retrieve() must return list, got {type(candidates)}"
    for c in candidates:
        assert 'content' in c, "Retrieval result missing 'content'"
        assert 'metadata' in c, "Retrieval result missing 'metadata'"
        assert 'rrf_score' in c, "Retrieval result missing 'rrf_score'"
    print(f"    ✓ Output: List[dict] with {len(candidates)} candidates, each has content/metadata/rrf_score")

    # Stage 3: Coarse Ranking -> must output List[Tuple[dict, float]]
    print("\n  [Stage 3] Coarse Ranking")
    coarse_ranked = coarse_ranker.rank(question, candidates, top_k=4)
    assert isinstance(coarse_ranked, list), f"CoarseRanker.rank() must return list, got {type(coarse_ranked)}"
    for item in coarse_ranked:
        assert isinstance(item, tuple) and len(item) == 2, "CoarseRanker output must be List[Tuple[dict, float]]"
        doc, score = item
        assert isinstance(doc, dict), f"Expected dict, got {type(doc)}"
        assert isinstance(score, float), f"Expected float, got {type(score)}"
    print(f"    ✓ Output: List[Tuple[dict, float]] with {len(coarse_ranked)} items")

    # Stage 4: Fine Ranking -> must output List[dict] with relevance_score, has_answer, reasoning
    print("\n  [Stage 4] Fine Ranking")
    coarse_docs = [doc for doc, _ in coarse_ranked]
    fine_ranked = fine_ranker.rank(question, coarse_docs)
    assert isinstance(fine_ranked, list), f"FineRanker.rank() must return list, got {type(fine_ranked)}"
    for doc in fine_ranked:
        assert 'content' in doc, "FineRanker result missing 'content'"
        assert 'metadata' in doc, "FineRanker result missing 'metadata'"
        assert 'relevance_score' in doc, "FineRanker result missing 'relevance_score'"
        assert 'has_answer' in doc, "FineRanker result missing 'has_answer'"
        assert 'reasoning' in doc, "FineRanker result missing 'reasoning'"
    print(f"    ✓ Output: List[dict] with {len(fine_ranked)} items, each has relevance_score/has_answer/reasoning")

    # Stage 5: Supplement (should_retrieve returns bool, expand_query returns str)
    print("\n  [Stage 5] Supplement")
    should_retrieve = supplement.should_retrieve(fine_ranked)
    assert isinstance(should_retrieve, bool), f"Supplement.should_retrieve() must return bool, got {type(should_retrieve)}"
    expanded_query = supplement.expand_query(question, fine_ranked)
    assert isinstance(expanded_query, str), f"Supplement.expand_query() must return str, got {type(expanded_query)}"
    print(f"    ✓ should_retrieve: bool={should_retrieve}, expand_query: str with {len(expanded_query)} chars")

    # Stage 6: Generation -> must output str
    print("\n  [Stage 6] Generation")
    answer = generator.generate(question, fine_ranked)
    assert isinstance(answer, str), f"Generator.generate() must return str, got {type(answer)}"
    assert len(answer) > 0, "Generator.generate() returned empty string"
    print(f"    ✓ Output: str with {len(answer)} chars")

    print("\n  ✓ Pipeline Flow Data Compatibility Tests PASSED")
    return True


def test_complete_pipeline_integration():
    """Test complete pipeline integration using the original RAGPipeline."""
    print("\n" + "="*60)
    print("Testing Complete Pipeline Integration")
    print("="*60)

    # Import the original RAGPipeline
    from main import RAGPipeline

    # Create pipeline
    pipeline = RAGPipeline()

    # Set up mock vector store
    pipeline.vector_store = MockVectorStore()

    # Index a test document
    test_doc_path = "C:/Users/LWB/Desktop/LLMRAG/data/测试文档.txt"
    if os.path.exists(test_doc_path):
        result = pipeline.index_document(test_doc_path)
        print(f"  [OK] Indexed test document: {result}")
    else:
        print(f"  [!] Test document not found at {test_doc_path}, using mock data")

    # Test query
    question = "链表和数组有什么区别？"
    print(f"\n  Testing question: {question}")

    result = pipeline.query(question, use_hyde=False)

    print(f"  [OK] Query completed")
    print(f"  [OK] Answer length: {len(result.answer)} chars")
    print(f"  [OK] Sources count: {len(result.sources)}")
    print(f"  [OK] Queries used: {result.queries_used}")
    print(f"  [OK] Pipeline trace keys: {list(result.pipeline_trace.keys())}")

    # Verify result structure
    assert isinstance(result.answer, str), "Answer must be string"
    assert isinstance(result.sources, list), "Sources must be list"
    assert isinstance(result.pipeline_trace, dict), "Pipeline trace must be dict"

    print("\n  ✓ Complete Pipeline Integration Tests PASSED")
    return True


# ============================================================
# Strategy Pattern Tests (for modular architecture)
# ============================================================

def test_strategy_pattern_interface():
    """Test that strategies follow the proper interface contract."""
    print("\n" + "="*60)
    print("Testing Strategy Pattern Interface")
    print("="*60)

    # Test HyDE Strategy Interface
    print("\n  Testing HyDE Strategy Interface...")
    from retrieval.hyde import HyDE

    hyde = HyDE()
    assert hasattr(hyde, 'classify_query_type'), "HyDE missing classify_query_type method"
    assert hasattr(hyde, 'generate_hypothetical_doc'), "HyDE missing generate_hypothetical_doc method"
    assert callable(hyde.classify_query_type), "classify_query_type must be callable"
    assert callable(hyde.generate_hypothetical_doc), "generate_hypothetical_doc must be callable"
    print("    ✓ HyDE interface verified")

    # Test Query Rewrite Strategy Interface
    print("\n  Testing Query Rewrite Strategy Interface...")
    from retrieval.query_rewrite import QueryRewrite

    rewriter = QueryRewrite()
    assert hasattr(rewriter, 'rewrite'), "QueryRewrite missing rewrite method"
    assert callable(rewriter.rewrite), "rewrite must be callable"
    print("    ✓ QueryRewrite interface verified")

    # Test Retrieval Strategy Interface
    print("\n  Testing Retrieval Strategy Interface...")
    from retrieval.multi_retriever import MultiRetriever

    retriever = MultiRetriever(MockVectorStore())
    assert hasattr(retriever, 'retrieve'), "MultiRetriever missing retrieve method"
    assert callable(retriever.retrieve), "retrieve must be callable"
    print("    ✓ Retrieval interface verified")

    # Test Coarse Ranker Strategy Interface
    print("\n  Testing Coarse Ranker Strategy Interface...")
    from retrieval.coarse_ranker import CoarseRanker

    ranker = CoarseRanker(MockVectorStore())
    assert hasattr(ranker, 'rank'), "CoarseRanker missing rank method"
    assert callable(ranker.rank), "rank must be callable"
    print("    ✓ CoarseRanker interface verified")

    # Test Fine Ranker Strategy Interface
    print("\n  Testing Fine Ranker Strategy Interface...")
    from retrieval.fine_ranker import FineRanker

    fine_ranker = FineRanker()
    assert hasattr(fine_ranker, 'rank'), "FineRanker missing rank method"
    assert callable(fine_ranker.rank), "rank must be callable"
    print("    ✓ FineRanker interface verified")

    # Test Supplement Strategy Interface
    print("\n  Testing Supplement Strategy Interface...")
    from retrieval.supplement import SupplementRetriever

    supplement = SupplementRetriever()
    assert hasattr(supplement, 'should_retrieve'), "SupplementRetriever missing should_retrieve method"
    assert hasattr(supplement, 'expand_query'), "SupplementRetriever missing expand_query method"
    assert callable(supplement.should_retrieve), "should_retrieve must be callable"
    assert callable(supplement.expand_query), "expand_query must be callable"
    print("    ✓ Supplement interface verified")

    # Test Generation Strategy Interface
    print("\n  Testing Generation Strategy Interface...")
    from generation.answer_gen import AnswerGenerator

    generator = AnswerGenerator()
    assert hasattr(generator, 'generate'), "AnswerGenerator missing generate method"
    assert callable(generator.generate), "generate must be callable"
    print("    ✓ Generation interface verified")

    print("\n  ✓ Strategy Pattern Interface Tests PASSED")
    return True


# ============================================================
# Main Test Runner
# ============================================================

def run_all_tests():
    """Run all end-to-end tests."""
    print("\n" + "#"*60)
    print("# RAGPipeline End-to-End Test Suite")
    print("#"*60)

    tests = [
        ("HyDE Interface", test_hyde_interface),
        ("Query Rewrite Interface", test_query_rewrite_interface),
        ("Retrieval Interface", test_retrieval_interface),
        ("Coarse Ranker Interface", test_coarse_ranker_interface),
        ("Fine Ranker Interface", test_fine_ranker_interface),
        ("Supplement Interface", test_supplement_interface),
        ("Generation Interface", test_generation_interface),
        ("Pipeline Flow Compatibility", test_pipeline_flow_data_compatibility),
        ("Strategy Pattern Interface", test_strategy_pattern_interface),
        ("Complete Pipeline Integration", test_complete_pipeline_integration),
    ]

    results = []
    start_time = time.time()

    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, "PASSED" if result else "FAILED", None))
        except Exception as e:
            results.append((test_name, "ERROR", str(e)))
            print(f"\n  ✗ {test_name} FAILED with error: {e}")

    end_time = time.time()

    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = sum(1 for _, status, _ in results if status == "PASSED")
    failed = sum(1 for _, status, _ in results if status == "FAILED")
    errors = sum(1 for _, status, _ in results if status == "ERROR")

    for test_name, status, error in results:
        symbol = "✓" if status == "PASSED" else ("✗" if status == "FAILED" else "!")
        print(f"  {symbol} {test_name}: {status}" + (f" - {error}" if error else ""))

    print("\n" + "-"*60)
    print(f"  Total: {len(results)} tests")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Errors: {errors}")
    print(f"  Time: {end_time - start_time:.2f}s")
    print("="*60)

    return failed == 0 and errors == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

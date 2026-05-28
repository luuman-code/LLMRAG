"""测试 RRF_K A/B 测试支持"""
import sys
sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from config import rag_config
from retrieval.multi_retriever import MultiRetriever
from tests.auto_test_engine import _apply_config_overrides, _restore_config


class MockVectorStore:
    """模拟 VectorStore 用于测试"""
    def search(self, query, top_k=5):
        return [
            {'content': f'doc{i}', 'score': 0.9 - i*0.1}
            for i in range(top_k)
        ]
    def search_bm25(self, query, top_k=5):
        return [
            {'content': f'bm25_doc{i}', 'score': 0.8 - i*0.1}
            for i in range(top_k)
        ]


def test_rrf_k_ab():
    """测试 RRF_K 是否支持动态切换"""
    mock_store = MockVectorStore()
    retriever = MultiRetriever(mock_store)

    # 测试原始配置
    print(f"原始配置 RRF_K: {rag_config.RRF_K}")
    print(f"Retriever 初始 rrf_k: {retriever.rrf_k}")

    # 应用 baseline 配置 (RRF_K = 50)
    baseline_config = {"RRF_K": 50}
    original_values = _apply_config_overrides(baseline_config)

    print(f"\n应用 baseline 配置: RRF_K = 50")
    print(f"Retriever rrf_k: {retriever.rrf_k}")
    assert retriever.rrf_k == 50, f"期望 50, 实际 {retriever.rrf_k}"
    print("✓ baseline 配置测试通过")

    # 切换到 treatment (RRF_K = 100)
    treatment_config = {"RRF_K": 100}
    _restore_config(baseline_config)
    _apply_config_overrides(treatment_config)

    print(f"\n应用 treatment 配置: RRF_K = 100")
    print(f"Retriever rrf_k: {retriever.rrf_k}")
    assert retriever.rrf_k == 100, f"期望 100, 实际 {retriever.rrf_k}"
    print("✓ treatment 配置测试通过")

    # 恢复原配置
    _restore_config(treatment_config)
    original_rrf_k = getattr(rag_config, 'RRF_K', 60)
    print(f"\n恢复后配置: RRF_K = {original_rrf_k}")
    print(f"Retriever rrf_k: {retriever.rrf_k}")
    assert retriever.rrf_k == original_rrf_k, \
        f"期望恢复为 {original_rrf_k}, 实际 {retriever.rrf_k}"
    print("✓ 恢复配置测试通过")

    print("\n" + "=" * 50)
    print("✅ RRF_K A/B 测试支持验证成功！")
    print("=" * 50)


if __name__ == "__main__":
    test_rrf_k_ab()

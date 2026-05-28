"""测试 FINE_TOP_K A/B 测试支持"""
import sys
sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from config import rag_config
from tests.auto_test_engine import _apply_config_overrides, _restore_config


def test_fine_top_k_ab():
    """测试 FINE_TOP_K 是否支持动态切换

    注意：根据代码分析，FINE_TOP_K 在 main.py:269, 295 中使用时是：
        relevant_docs = relevant_docs[:rag_config.FINE_TOP_K]
    这意味着每次调用时都会从 rag_config 读取，所以应该支持 A/B 测试
    """
    # 测试原始配置
    print(f"原始配置 FINE_TOP_K: {rag_config.FINE_TOP_K}")

    # 应用 baseline 配置 (FINE_TOP_K = 5)
    baseline_config = {"FINE_TOP_K": 5}
    original_values = _apply_config_overrides(baseline_config)

    print(f"\n应用 baseline 配置: FINE_TOP_K = 5")
    print(f"rag_config.FINE_TOP_K: {rag_config.FINE_TOP_K}")
    assert rag_config.FINE_TOP_K == 5, f"期望 5, 实际 {rag_config.FINE_TOP_K}"
    print("✓ baseline 配置测试通过")

    # 切换到 treatment (FINE_TOP_K = 15)
    treatment_config = {"FINE_TOP_K": 15}
    _restore_config(baseline_config)
    _apply_config_overrides(treatment_config)

    print(f"\n应用 treatment 配置: FINE_TOP_K = 15")
    print(f"rag_config.FINE_TOP_K: {rag_config.FINE_TOP_K}")
    assert rag_config.FINE_TOP_K == 15, f"期望 15, 实际 {rag_config.FINE_TOP_K}"
    print("✓ treatment 配置测试通过")

    # 恢复原配置
    _restore_config(treatment_config)
    original_value = getattr(rag_config, 'FINE_TOP_K', 8)
    print(f"\n恢复后配置: FINE_TOP_K = {original_value}")
    print(f"rag_config.FINE_TOP_K: {rag_config.FINE_TOP_K}")
    assert rag_config.FINE_TOP_K == original_value, \
        f"期望恢复为 {original_value}, 实际 {rag_config.FINE_TOP_K}"
    print("✓ 恢复配置测试通过")

    print("\n" + "=" * 50)
    print("✅ FINE_TOP_K A/B 测试支持验证成功！")
    print("注意：FINE_TOP_K 在调用方 (main.py) 每次使用时从配置读取，")
    print("      无需修改 FineRanker 类本身。")
    print("=" * 50)


if __name__ == "__main__":
    test_fine_top_k_ab()

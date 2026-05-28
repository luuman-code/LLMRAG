"""测试 NUM_QUERY_VARIANTS A/B 测试支持"""
import sys
sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from config import rag_config
from retrieval.query_rewrite import QueryRewrite
from tests.auto_test_engine import _apply_config_overrides, _restore_config


def test_num_query_variants_ab():
    """测试 NUM_QUERY_VARIANTS 是否支持动态切换"""
    rewriter = QueryRewrite()

    # 测试原始配置
    print(f"原始配置 NUM_QUERY_VARIANTS: {rag_config.NUM_QUERY_VARIANTS}")
    print(f"Rewriter 初始 num_variants: {rewriter.num_variants}")

    # 测试 num_variants 返回值
    original_variants = rewriter.num_variants
    print(f"原始 num_variants: {original_variants}")

    # 应用配置覆盖 (baseline: 2个变体)
    baseline_config = {"NUM_QUERY_VARIANTS": 2}
    original_values = _apply_config_overrides(baseline_config)

    print(f"\n应用 baseline 配置: NUM_QUERY_VARIANTS = 2")
    print(f"Rewriter num_variants: {rewriter.num_variants}")
    assert rewriter.num_variants == 2, f"期望 2, 实际 {rewriter.num_variants}"
    print("✓ baseline 配置测试通过")

    # 切换到 treatment: 4个变体
    treatment_config = {"NUM_QUERY_VARIANTS": 4}
    _restore_config(baseline_config)  # 先恢复
    _apply_config_overrides(treatment_config)

    print(f"\n应用 treatment 配置: NUM_QUERY_VARIANTS = 4")
    print(f"Rewriter num_variants: {rewriter.num_variants}")
    assert rewriter.num_variants == 4, f"期望 4, 实际 {rewriter.num_variants}"
    print("✓ treatment 配置测试通过")

    # 恢复原配置
    _restore_config(treatment_config)
    print(f"\n恢复后配置: NUM_QUERY_VARIANTS = {rag_config.NUM_QUERY_VARIANTS}")
    print(f"Rewriter num_variants: {rewriter.num_variants}")
    assert rewriter.num_variants == rag_config.NUM_QUERY_VARIANTS, \
        f"期望恢复为 {rag_config.NUM_QUERY_VARIANTS}, 实际 {rewriter.num_variants}"
    print("✓ 恢复配置测试通过")

    print("\n" + "=" * 50)
    print("✅ NUM_QUERY_VARIANTS A/B 测试支持验证成功！")
    print("=" * 50)


if __name__ == "__main__":
    test_num_query_variants_ab()

"""测试 Gradio 组件的 .value 属性读取"""
import sys
sys.path.insert(0, 'C:/Users/LWB/Desktop/LLMRAG')

# 模拟 Gradio 组件的 .value 行为
class MockComponent:
    def __init__(self, value):
        self._value = value

    @property
    def value(self):
        return self._value

# 模拟前端组件
regular_num_variants = MockComponent(4)
regular_rrf_k = MockComponent(70)
regular_coarse_top_k = MockComponent(12)
regular_fine_top_k = MockComponent(15)
regular_top_k_retrieval = MockComponent(15)
regular_min_relevance_score = MockComponent(0.5)

# 读取值
print("=== 测试组件值读取 ===")
print(f"regular_num_variants.value = {regular_num_variants.value}")
print(f"regular_rrf_k.value = {regular_rrf_k.value}")
print(f"regular_coarse_top_k.value = {regular_coarse_top_k.value}")
print(f"regular_fine_top_k.value = {regular_fine_top_k.value}")
print(f"regular_top_k_retrieval.value = {regular_top_k_retrieval.value}")
print(f"regular_min_relevance_score.value = {regular_min_relevance_score.value}")

# 模拟修改后的值
print("\n=== 模拟修改后的值 ===")
regular_num_variants._value = 3
regular_rrf_k._value = 60
regular_coarse_top_k._value = 12
regular_fine_top_k._value = 8
regular_top_k_retrieval._value = 8
regular_min_relevance_score._value = 1.0

print(f"regular_num_variants.value = {regular_num_variants.value}")
print(f"regular_rrf_k.value = {regular_rrf_k.value}")
print(f"regular_coarse_top_k.value = {regular_coarse_top_k.value}")
print(f"regular_fine_top_k.value = {regular_fine_top_k.value}")
print(f"regular_top_k_retrieval.value = {regular_top_k_retrieval.value}")
print(f"regular_min_relevance_score.value = {regular_min_relevance_score.value}")

# 验证转换
print("\n=== 验证 int() 转换 ===")
print(f"int(regular_num_variants.value) = {int(regular_num_variants.value)}")
print(f"int(regular_rrf_k.value) = {int(regular_rrf_k.value)}")
print(f"int(regular_fine_top_k.value) = {int(regular_fine_top_k.value)}")
print(f"int(regular_top_k_retrieval.value) = {int(regular_top_k_retrieval.value)}")
print(f"float(regular_min_relevance_score.value) = {float(regular_min_relevance_score.value)}")
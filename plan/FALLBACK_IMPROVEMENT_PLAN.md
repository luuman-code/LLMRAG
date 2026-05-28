# 后备机制检索质量改进方案

> 文档时间: 2026-05-25
> 基于问题: 答案文档排名靠后问题总结报告

---

## 一、问题分析

### 1.1 当前后备机制问题

```
后备触发 → 搜索 ALL 文档类型 → 引入噪声 → 答案文档被挤出 top_k
```

| 问题 | 说明 |
|------|------|
| **全索引搜索** | 搜索所有文档类型，引入大量噪声 |
| **无针对性** | 不区分答案可能在哪些类型中 |
| **权重稀释** | 相关文档被不相关文档稀释 |

### 1.2 后备触发条件

| 类型 | 触发条件 | 代码位置 |
|------|---------|---------|
| **1. 初始后备** | confidence = LOW/UNKNOWN 或 doc_type = unknown | `_should_fallback()` |
| **2. Early Fallback** | 检索质量检查失败（combined_score < threshold） | `_check_retrieval_quality()` |
| **3. Late Fallback** | 融合后结果为空或分数 < 0.01 | `retrieve()` 后续检查 |

---

## 二、改进方案

### 方案一：智能扩展搜索范围（推荐）

**思路**：不是搜索所有类型，而是根据查询特征推断可能包含答案的文档类型

```
后备触发
    ↓
分析查询特征 → 推断答案可能在哪些文档类型
    ↓
只搜索推断的类型 + 原始类型
```

**实现**：
1. 建立"答案关键词 → 文档类型"的映射
2. 根据查询中的关键答案线索选择目标类型

```python
# 答案关键词到文档类型的映射
ANSWER_TYPE_HINTS = {
    "模型": ["code", "architecture"],           # 配置、模型名称
    "使用": ["manual", "faq"],                  # 使用方法
    "如何": ["faq", "manual"],                  # 操作问题
    "规定": ["policy", "legal"],                # 政策规定
    "代码": ["code"],                           # 代码相关
    "架构": ["architecture"],                    # 架构相关
    "配置": ["code"],                           # 配置相关
}
```

---

### 方案二：利用引用信息过滤

**思路**：后备搜索时，使用 LLM 路由提取的引用信息进行过滤

```python
# 当前 LLM 路由提取的信息
where_filter = {
    '$and': [
        {'source': {'$contains': 'LLMRAG项目'}},
        {'heading': {'$contains': '核心技术栈'}}
    ]
}
```

**改进**：后备搜索时应用 `where_filter`，而不是搜索所有文档

```python
# 改进后的后备逻辑
if fallback_triggered:
    # 使用引用信息过滤，而不是搜索所有类型
    if route_decision.where_filter:
        # 应用过滤器，只搜索匹配过滤条件的文档
        filtered_results = search_with_filter(where_filter)
    else:
        # 没有过滤器时，才扩展搜索其他类型
        expanded_types = get_related_types(route_decision.doc_type)
        search_multiple_collections(expanded_types)
```

---

### 方案三：分层后备机制

**思路**：设置多层后备，逐步扩展搜索范围

```
Level 1: 原始类型检索 (e.g., manual)
    ↓ 质量不达标
Level 2: 同类别相关类型 (e.g., manual + faq)
    ↓ 质量不达标
Level 3: 全部类型 (last resort)
```

**实现**：

```python
# 分层后备配置
FALLBACK_LEVELS = {
    1: [],  # 原始类型
    2: ["faq", "manual"],           # 同领域相关
    3: ["code", "architecture"],    # 技术相关
    4: ["*"]                         # 全部（最后手段）
}
```

---

### 方案四：基于历史质量的动态类型选择

**思路**：根据历史检索质量，动态决定扩展哪些类型

```python
# 统计各文档类型的平均检索质量
TYPE_QUALITY_HISTORY = {
    "faq": 0.85,
    "manual": 0.72,
    "code": 0.65,
    "architecture": 0.58,
}

def get_best_fallback_types(current_type):
    """返回质量最好的后备类型"""
    # 优先选择历史质量高的类型
    sorted_types = sorted(
        TYPE_QUALITY_HISTORY.items(),
        key=lambda x: x[1],
        reverse=True
    )
    # 返回质量最高且不是当前类型的
    return [t for t, _ in sorted_types if t != current_type][:3]
```

---

## 三、方案对比总结

| 方案 | 准确性 | 复杂度 | 噪声控制 | 推荐 |
|------|--------|--------|---------|------|
| 一：智能扩展 | ⭐⭐⭐⭐ | 中 | 好 | **推荐** |
| 二：引用过滤 | ⭐⭐⭐⭐⭐ | 高 | 最好 | 理想但复杂 |
| 三：分层后备 | ⭐⭐⭐ | 低 | 中 | 简单有效 |
| 四：历史质量 | ⭐⭐⭐ | 中 | 好 | 需要数据积累 |

---

## 四、推荐实施路径

### 第一步：快速修复（方案一简化版）

```python
# 在 _get_collections_to_search 中改进
def _get_collections_to_search(self, route_decision, include_all=False):
    if include_all or self._should_fallback(route_decision):
        # 智能扩展：只扩展相关类型
        related_types = self._get_related_types(route_decision.doc_type)
        return [route_decision.doc_type] + related_types
    return [route_decision.doc_type]

def _get_related_types(self, doc_type):
    """根据类型返回可能相关的其他类型"""
    related_map = {
        "faq": ["manual", "code"],        # 操作问题可能在代码中
        "manual": ["faq", "code"],        # 手册可能在代码中有示例
        "code": ["architecture", "manual"], # 代码可能与架构相关
        "policy": ["legal"],
        "report": [],
        "legal": ["policy"],
    }
    return related_map.get(doc_type, ["faq", "manual", "code"])
```

### 第二步：完整实现（方案一 + 引用过滤）

---

## 五、预期效果

| 指标 | 当前 | 改进后 |
|------|------|--------|
| 后备搜索范围 | 全部类型 | 相关类型（2-3个） |
| 噪声引入 | 高 | 低 |
| 答案文档排名 | 可能挤出 top_k | 保持在 top_k 内 |
| 检索延迟 | 高 | 中 |

# 后备机制综合改进方案

> 文档时间: 2026-05-25
> 基于版本: LLMRAG v1.0
> 整合方案: 方案一（智能扩展搜索范围）+ 方案二（引用过滤）+ 方案三（分层后备机制）

---

## 一、问题背景

### 1.1 当前后备机制问题

```
后备触发 → 搜索 ALL 文档类型 → 引入大量噪声 → 答案文档被挤出 top_k
```

| 问题 | 说明 |
|------|------|
| **全索引搜索** | 搜索所有文档类型，引入大量噪声 |
| **无针对性** | 不区分答案可能在哪些类型中 |
| **权重稀释** | 相关文档被不相关文档稀释 |

### 1.2 当前后备触发条件

| 类型 | 触发条件 |
|------|---------|
| **1. 初始后备** | confidence = LOW/UNKNOWN 或 doc_type = unknown |
| **2. Early Fallback** | 检索质量检查失败（combined_score < threshold） |
| **3. Late Fallback** | 融合后结果为空或分数 < 0.01 |

---

## 二、方案整合设计

### 2.1 三者关系澄清

| 方案 | 作用层级 | 作用对象 | 目的 |
|------|---------|---------|------|
| **方案一：智能扩展** | 文档类型之间 | 搜索范围 | 控制"搜索哪些类型" |
| **方案二：引用过滤** | 文档类型内部 | metadata 过滤 | 控制"每个类型内搜哪些" |
| **方案三：分层扩展** | 文档类型之间 | 扩展顺序 | 控制"怎么逐步扩展" |

### 2.2 整合后的分层策略

```
┌─────────────────────────────────────────────────────────────┐
│  分层搜索（方案三）：控制"搜索哪些文档类型"              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Layer 0: [faq]              ← 原始类型（已检索过）       │
│      ↓                                                    │
│  Layer 1: [faq, manual]      ← 第一优先级相关类型        │
│      ↓                                                    │
│  Layer 2: [faq, manual, code] ← 第二优先级相关类型      │
│      ↓                                                    │
│  Layer 3: [全部类型]             ← 全索引（最后手段）     │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  引用过滤（方案二）：控制"每个类型内搜哪些文档"          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  在每一层中，优先使用引用过滤进行搜索：                     │
│                                                             │
│  where_filter = {                                           │
│      '$and': [                                             │
│          {'source': {'$contains': 'LLMRAG项目'}},         │
│          {'heading': {'$contains': '核心技术栈'}}          │
│      ]                                                      │
│  }                                                         │
│                                                             │
│  - 只搜索满足过滤条件的文档                                 │
│  - 如果过滤结果不足，再补充无过滤搜索                       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 三、类型相关性映射

### 3.1 方案一：答案关键词到文档类型的映射

```python
# 答案关键词 → 可能包含答案的文档类型
ANSWER_TYPE_HINTS = {
    # 技术配置类
    "模型": ["code", "architecture"],           # 配置、模型名称
    "配置": ["code"],                          # 配置相关
    "代码": ["code"],                          # 代码相关
    "架构": ["architecture"],                  # 架构相关

    # 操作使用类
    "使用": ["manual", "faq"],                 # 使用方法
    "如何": ["faq", "manual"],                 # 操作问题
    "流程": ["policy", "manual"],              # 流程相关

    # 政策规定类
    "规定": ["policy", "legal"],               # 政策规定
    "标准": ["policy", "report"],              # 标准相关

    # 其他
    "策略": ["architecture", "faq"],           # 策略相关
}
```

### 3.2 方案三：文档类型优先级映射

```python
# 每个类型的相关类型按优先级排序
RELATED_TYPES_BY_PRIORITY = {
    "faq": [
        {"priority": 1, "types": ["manual"]},           # 操作手册
        {"priority": 2, "types": ["code"]},              # 代码示例
        {"priority": 3, "types": ["architecture"]},      # 架构说明
    ],
    "manual": [
        {"priority": 1, "types": ["faq"]},               # 常见问题
        {"priority": 2, "types": ["code"]},              # 代码示例
        {"priority": 3, "types": ["architecture"]},     # 架构相关
    ],
    "code": [
        {"priority": 1, "types": ["architecture"]},     # 架构设计
        {"priority": 2, "types": ["manual"]},             # 使用说明
        {"priority": 3, "types": ["faq"]},               # 相关问题
    ],
    "architecture": [
        {"priority": 1, "types": ["code"]},              # 代码实现
        {"priority": 2, "types": ["manual"]},             # 文档说明
        {"priority": 3, "types": ["faq"]},               # 相关问题
    ],
    "policy": [
        {"priority": 1, "types": ["legal"]},              # 法律条款
        {"priority": 2, "types": ["report"]},             # 报告数据
    ],
    "report": [
        {"priority": 1, "types": ["policy"]},            # 相关政策
    ],
    "legal": [
        {"priority": 1, "types": ["policy"]},            # 相关政策
    ],
}
```

---

## 四、整合后的后备流程

### 4.1 分层后备决策

```
后备触发
    │
    ├── 评估当前结果质量
    │       │
    │       └── 质量达标？ → Yes → 返回当前结果
    │       │
    │       No ↓
    │
    ├── Layer 1: 扩展到第一优先级相关类型
    │       │
    │       ├── 在新类型中使用引用过滤搜索
    │       │
    │       └── 质量达标？ → Yes → 返回合并结果
    │       │
    │       No ↓
    │
    ├── Layer 2: 扩展到第二优先级相关类型
    │       │
    │       ├── 在新类型中使用引用过滤搜索
    │       │
    │       └── 质量达标？ → Yes → 返回合并结果
    │       │
    │       No ↓
    │
    ├── Layer 3: 使用引用过滤进行全索引搜索
    │       │
    │       └── 质量达标？ → Yes → 返回合并结果
    │       │
    │       No ↓
    │
    └── Layer 4: 无过滤全索引搜索（最后手段）
            │
            └── 返回最终合并结果
```

### 4.2 引用过滤优先级

```
在每一层搜索中，按以下优先级尝试：

Priority 1: 增强分级过滤器 (enhanced_graded_filters)
    │
    ├── exact: 精确匹配
    ├── number_converted: 数字格式转换
    ├── partial: 部分匹配
    └── relaxed: 宽松匹配

Priority 2: 分级过滤器 (graded_filters)
    │
    ├── level 3: doc + chapter + keyword
    ├── level 2: doc + chapter
    └── level 1: doc only

Priority 3: 单一过滤器 (where_filter)
    │
    └── doc + chapter + keyword 组合

Priority 4: 无过滤搜索（补充过滤器结果）
```

---

## 五、代码实现

### 5.1 分层获取后备类型

```python
def _get_fallback_layers(self, route_decision: RouteDecision) -> List[List[str]]:
    """
    获取分层的后备搜索范围

    Returns:
        List of layers, each layer is a list of doc_type to search
    """
    doc_type = route_decision.doc_type
    all_types = self._all_doc_types

    # Layer 0: 已检索的类型（跳过）
    # Layer 1: 第一优先级相关类型
    layer1 = self._get_related_types(doc_type, priority=1)

    # Layer 2: 第二优先级相关类型
    layer2 = self._get_related_types(doc_type, priority=2)

    # Layer 3: 全索引（最后手段）
    layer3 = all_types

    return [layer1, layer2, layer3]


def _get_related_types(self, doc_type: str, priority: int = 1) -> List[str]:
    """根据优先级获取相关类型"""
    related_map = RELATED_TYPES_BY_PRIORITY.get(doc_type, [])

    for item in related_map:
        if item["priority"] == priority:
            return item["types"]

    return []


def _get_filtered_search_method(self, route_decision: RouteDecision):
    """获取应该使用的过滤器搜索方法"""
    if hasattr(route_decision, 'enhanced_graded_filters') and route_decision.enhanced_graded_filters:
        return 'enhanced'
    elif hasattr(route_decision, 'graded_filters') and route_decision.graded_filters:
        return 'graded'
    elif hasattr(route_decision, 'where_filter') and route_decision.where_filter:
        return 'single'
    return None
```

### 5.2 改进后的后备搜索

```python
def _fallback_search_with_layers(self, query, route_decision, top_k):
    """
    分层后备搜索
    """
    all_results = []
    layers = self._get_fallback_layers(route_decision)
    filter_method = self._get_filtered_search_method(route_decision)

    for layer_idx, layer_types in enumerate(layers):
        self.logger.info(f"Fallback Layer {layer_idx + 1}: searching {layer_types}")

        layer_results = []

        for doc_type in layer_types:
            if filter_method == 'enhanced':
                results, level, var_type = self._dense_search_with_enhanced_filter(
                    query, doc_type,
                    route_decision.enhanced_graded_filters,
                    top_k
                )
            elif filter_method == 'graded':
                results, level = self._dense_search_with_graded_filter(
                    query, doc_type,
                    route_decision.graded_filters,
                    top_k
                )
            elif filter_method == 'single':
                results = self._dense_search_with_filter(
                    query, doc_type,
                    route_decision.where_filter,
                    top_k
                )
            else:
                results = self._dense_search(query, doc_type, top_k)

            layer_results.extend(results)

        # 评估本层结果质量
        if self._is_quality_enough(layer_results, all_results, top_k):
            self.logger.info(f"Fallback Layer {layer_idx + 1}: quality sufficient")
            all_results.extend(layer_results)
            break
        else:
            self.logger.info(f"Fallback Layer {layer_idx + 1}: quality insufficient, continue to next layer")
            all_results.extend(layer_results)

    return all_results
```

---

## 六、预期效果

### 6.1 改进对比

| 指标 | 改进前 | 改进后 |
|------|--------|--------|
| **搜索范围控制** | 全部类型 | 相关类型（分层） |
| **过滤精度** | 无过滤 | 优先引用过滤 |
| **噪声引入** | 高 | 低 |
| **答案召回** | 可能丢失 | 分层保障 |
| **扩展策略** | 一步到位 | 渐进扩展 |

### 6.2 改进后的后备触发流程

```
后备触发
    │
    ├── Step 1: 使用引用过滤搜索 [faq, manual]
    │       └── 结果 + 质量评估
    │               │
    │               ├── 质量达标 → 返回
    │               └── 质量不达标 ↓
    │
    ├── Step 2: 使用引用过滤搜索 [faq, manual, code]
    │       └── 结果 + 质量评估
    │               │
    │               ├── 质量达标 → 返回
    │               └── 质量不达标 ↓
    │
    ├── Step 3: 使用引用过滤搜索全部类型
    │       └── 结果 + 质量评估
    │               │
    │               ├── 质量达标 → 返回
    │               └── 质量不达标 ↓
    │
    └── Step 4: 无过滤全索引搜索（最后手段）
            └── 返回最终结果
```

---

## 七、质量评估方案

### 7.1 当前质量评估的问题

当前的 `_check_retrieval_quality` 方法存在以下问题：

| 问题 | 说明 |
|------|------|
| **绝对阈值判断** | 基于固定阈值，不是相对比较 |
| **无法跨层评估** | 不能判断"这层结果是否比上一层足够好" |
| **只看分数** | 不考虑结果的相关性 |

### 7.2 分层质量评估的需求

在分层后备中，我们需要的是**相对评估**：

| 评估方式 | 当前实现 | 分层后备需求 |
|---------|---------|-------------|
| 判断类型 | 绝对阈值 | 相对趋势 |
| 评估对象 | 单次检索质量 | 多层扩展增益 |
| 停止条件 | 分数 < 阈值 | 扩展增益递减 |

### 7.3 质量评估实现方案

#### 方案A：基于召回率的质量评估

```python
def _is_quality_enough_for_fallback(
    current_layer_results,    # 当前层新增结果
    all_previous_results,     # 所有之前层的结果
    top_k
):
    """
    判断当前层结果是否足够好，可以停止扩展
    """
    # 1. 检查新增了多少相关结果
    new_results = [
        r for r in current_layer_results
        if r['content'] not in [p['content'] for p in all_previous_results]
    ]

    # 2. 如果新增结果很少，说明扩展边际效益低
    if len(new_results) < top_k * 0.2:  # 新增少于 20%
        return True  # 停止扩展

    # 3. 检查新增结果的平均分数
    if new_results:
        avg_new_score = sum(r['score'] for r in new_results) / len(new_results)

        # 如果新增结果平均分很低，说明质量差
        if avg_new_score < 0.3:
            return True  # 停止扩展

    return False  # 继续扩展
```

#### 方案B：基于分数趋势的评估

```python
def _should_continue_fallback(
    layer_scores,  # 每层的最高分数列表
    layer_counts   # 每层的结果数量列表
):
    """
    基于分数趋势判断是否继续扩展
    """
    if len(layer_scores) < 2:
        return True

    # 最后一层分数明显下降
    if layer_scores[-1] < layer_scores[-2] * 0.7:
        return False

    # 结果数量增长放缓
    if layer_counts[-1] <= layer_counts[-2] * 1.1:
        return False

    return True
```

#### 方案C：综合质量评估（推荐实现）

```python
def _evaluate_fallback_continuation(
    self,
    current_layer_new_results: List[Dict],
    all_results: List[Dict],
    top_k: int
) -> Tuple[bool, str]:
    """
    评估是否继续分层扩展

    Returns:
        (should_continue, reason)
    """
    # 1. 新增结果数量检查
    new_count = len(current_layer_new_results)
    if new_count == 0:
        return False, "no_new_results"

    # 2. 新增比例检查
    new_ratio = new_count / top_k
    if new_ratio < 0.2:
        return False, f"diminishing_returns: new_ratio={new_ratio:.2f}"

    # 3. 新增结果质量检查
    if new_count > 0:
        avg_new_score = sum(r.get('score', 0) for r in current_layer_new_results) / new_count
        if avg_new_score < 0.2:
            return False, f"low_new_quality: avg_score={avg_new_score:.3f}"

    # 4. 累积结果数量上限检查
    total_count = len(all_results)
    if total_count >= top_k * 3:
        return False, f"max_results_reached: total={total_count}"

    # 5. 分数趋势检查
    if len(all_results) >= top_k:
        # 获取当前所有结果的分数
        all_scores = [r.get('score', 0) for r in all_results]
        top_scores = sorted(all_scores, reverse=True)[:top_k]
        avg_top_score = sum(top_scores) / len(top_scores)

        # 如果 top_k 结果的平均分很低，说明整体质量差
        if avg_top_score < 0.15:
            return True, f"low_top_quality: avg={avg_top_score:.3f}, continuing to find better results"

    return True, "continue"


def _is_quality_enough(
    self,
    current_results: List[Dict],
    all_previous_results: List[Dict],
    top_k: int
) -> bool:
    """
    综合判断当前层结果质量是否足够
    """
    should_continue, reason = self._evaluate_fallback_continuation(
        current_results, all_previous_results, top_k
    )

    if not should_continue:
        self.logger.info(f"Quality check failed: {reason}")
        return True  # 质量足够，停止扩展

    return False  # 继续扩展
```

### 7.4 质量评估流程图

```
每层搜索完成后
    │
    ├── 计算新增结果数量
    │
    ├── 计算新增结果比例 (new_count / top_k)
    │
    ├── 计算新增结果平均分数
    │
    ├── 评估
    │   │
    │   ├── new_count == 0 → 停止（无新增）
    │   │
    │   ├── new_ratio < 0.2 → 停止（边际效益递减）
    │   │
    │   ├── avg_new_score < 0.2 → 停止（新增质量差）
    │   │
    │   ├── total_count >= top_k * 3 → 停止（达到上限）
    │   │
    │   └── 否则 → 继续扩展
    │
    └── 返回 (should_continue, reason)
```

### 7.5 与现有代码的整合

将新的质量评估方法整合到分层后备搜索中：

```python
def _fallback_search_with_layers(self, query, route_decision, top_k):
    """
    分层后备搜索
    """
    all_results = []           # 所有之前层的结果
    layers = self._get_fallback_layers(route_decision)
    filter_method = self._get_filtered_search_method(route_decision)

    for layer_idx, layer_types in enumerate(layers):
        self.logger.info(f"Fallback Layer {layer_idx + 1}: searching {layer_types}")

        layer_results = []

        for doc_type in layer_types:
            # ... 搜索逻辑（省略） ...
            layer_results.extend(results)

        # 去重合并
        all_results = self._merge_results(all_results, layer_results)

        # 使用新的质量评估方法
        should_continue, reason = self._evaluate_fallback_continuation(
            current_layer_new_results=layer_results,
            all_results=all_results,
            top_k=top_k
        )

        if not should_continue:
            self.logger.info(f"Fallback Layer {layer_idx + 1}: quality sufficient ({reason})")
            break
        else:
            self.logger.info(f"Fallback Layer {layer_idx + 1}: continuing ({reason})")

    return all_results
```

---

## 八、配置项

```python
# config/rag_config.py

# 是否启用分层后备
LAYERED_FALLBACK_ENABLED = True

# 每层扩展的类型数量
FALLBACK_LAYER_SIZE = 2  # 每层扩展2个相关类型

# 是否优先使用引用过滤
FILTER_FIRST_IN_FALLBACK = True

# 质量阈值（相对于top_k的比例）
FALLBACK_QUALITY_THRESHOLD_RATIO = 0.5  # 达到top_k * 0.5 认为质量足够

# 质量评估参数
MIN_NEW_RATIO = 0.2          # 最小新增比例，低于此值停止扩展
MIN_NEW_SCORE = 0.2          # 最小新增结果平均分
MIN_TOP_SCORE = 0.15         # top_k 结果最小平均分
MAX_RESULTS_RATIO = 3.0      # 最大结果数量比例
```

---

## 九、实施优先级

| 优先级 | 方案 | 难度 | 效果 |
|--------|------|------|------|
| 1 | 方案二（引用过滤后备） | 低 | 已实现 |
| 2 | 方案三（分层扩展） | 中 | 待实现 |
| 3 | 质量评估方案 | 中 | 待实现 |
| 4 | 方案一（类型映射） | 中 | 长期优化 |

---

## 十、总结

本方案通过整合三个方案，实现了后备机制的精细化控制：

1. **方案一**：提供类型相关性的先验知识
2. **方案二**：在每层搜索中优先使用引用过滤，减少噪声
3. **方案三**：分层逐步扩展，保证召回的同时控制噪声

三者结合，既保证了答案文档不会因为搜索范围太小而被遗漏，又避免了无差别全索引搜索带来的噪声问题。

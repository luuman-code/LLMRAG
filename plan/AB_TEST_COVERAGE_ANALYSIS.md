# LLMRAG A/B 测试适用性分析

## 一、当前已实现 A/B 测试的机制

| 配置项 | 机制 | 实现文件 | 状态 |
|--------|------|----------|------|
| `HYDE_STRATEGY` | v1 vs v2 HyDE策略 | `retrieval/hyde.py` | ✅ 已实现 |
| `HAS_ANSWER_MODE` | keyword vs semantic 判断 | `retrieval/fine_ranker.py` | ✅ 已实现 |

---

## 二、A/B 测试机制实现原理

### 核心流程

```
run_ab_test() 被调用
       │
       ├── baseline_config = {"HYDE_STRATEGY": "v1"}
       │         │
       │         └── _apply_config_overrides({"HYDE_STRATEGY": "v1"})
       │                    │
       │                    └── setattr(rag_config, "HYDE_STRATEGY", "v1")
       │                    │
       │                    └── RAG 查询 → hyde.py 选择 _xxx_v1()
       │
       └── treatment_config = {"HYDE_STRATEGY": "v2"}
                 │
                 └── _apply_config_overrides({"HYDE_STRATEGY": "v2"})
                          │
                          └── setattr(rag_config, "HYDE_STRATEGY", "v2")
                          │
                          └── RAG 查询 → hyde.py 选择 _xxx_v2()
```

### 关键技术

1. **配置路由**：在机制脚本中通过 `getattr(rag_config, 'STRATEGY', 'default')` 动态读取
2. **配置覆盖**：`_apply_config_overrides()` 临时修改运行时配置
3. **配置恢复**：`_restore_config()` 测试完成后还原，不影响后续使用

---

## 三、各机制 A/B 测试适用性分析

### ✅ 适合 A/B 测试的机制

| 机制 | 配置项 | 原因 |
|------|--------|------|
| **HyDE 策略** | `HYDE_STRATEGY` | 纯运行时切换，不影响索引，效果可直接量化 |
| **has_answer 判断模式** | `HAS_ANSWER_MODE` | 语义判断 vs 关键词判断，差异明确可对比 |
| **查询变体数量** | `NUM_QUERY_VARIANTS` | 调整召回率，2/3/4变体可直接对比 precision/recall |
| **RRF_K 融合参数** | `RRF_K` | 控制 Dense/Sparse 融合权重，50/60/70 可对比 |
| **粗排候选数量** | `COARSE_TOP_K` | 影响召回与速度的平衡 |
| **精排候选数量** | `FINE_TOP_K` | 影响最终质量与耗时的平衡 |

---

### ⚠️ 有限适用（需谨慎）

| 机制 | 配置项 | 限制原因 |
|------|--------|----------|
| **分块大小** | `CHUNK_SIZE` | 改变后需重建索引，测试成本高；但对检索粒度影响大 |
| **分块重叠** | `CHUNK_OVERLAP` | 同上，且收益不确定 |
| **补充检索阈值** | `MIN_RELEVANCE_SCORE` | 阈值敏感性高，可能导致检索结果剧烈变化 |
| **Embedding 模型** | `EMBEDDING_MODEL` | 改变后需重建向量库，测试成本极高 |

---

### ❌ 不适合 A/B 测试的机制

| 机制 | 配置项 | 原因 |
|------|--------|------|
| **向量存储后端** | - | 涉及数据存储格式变更，无法快速切换对比 |
| **检索类型切换** | `USE_DENSE_RETRIEVAL` | Dense only vs Hybrid 架构差异大，非参数调优 |
| **Embedding 维度** | - | 改变后需重建整个向量库 |
| **分块策略注册表** | `ChunkingStrategyRegistry` | 按文档类型固定，需提前规划，运行时切换意义不大 |
| **Reranker 模型** | `RERANKER_MODEL` | 模型变更需重建索引，且模型差异不可控 |
| **LLM 模型** | `SMALL_MODEL` / `LARGE_MODEL` | 模型差异不可控，不属于"同一机制的不同实现" |

---

## 四、决策矩阵

```
收益
  高
   │
   │  ✅ HyDE策略    ✅ has_answer模式
   │  ✅ 查询变体数  ✅ RRF_K
   │  ✅ 粗排/精排数量
   │
   │  ⚠️ 分块大小    ⚠️ 补充检索阈值
   │
   │  ❌ 向量存储后端  ❌ Dense/Sparse切换
   │  ❌ Embedding模型  ❌ Reranker模型
   │
  低
   └─────────────────────────────────────► 测试成本
         低              中              高
```

---

## 五、扩展 A/B 测试的修改清单

### 需要修改的模块

| 文件 | 配置项 | 修改内容 | 难度 |
|------|--------|----------|------|
| `query_rewrite.py` | `NUM_QUERY_VARIANTS` | 添加 `num_variants` 属性从配置读取 | 低 |
| `coarse_ranker.py` | `COARSE_TOP_K` | 添加 `_top_k` 属性从配置读取 | 中 |
| `fine_ranker.py` | `FINE_TOP_K` | 添加 `_top_k` 属性从配置读取 | 中 |
| `supplement.py` | `MIN_RELEVANCE_SCORE` | 添加 `min_relevance` 属性从配置读取 | 低 |
| `multi_retriever.py` | `RRF_K` | 添加 `rrf_k` 属性从配置读取 | 低 |

### config/rag_config.py 新增配置项

```python
# ========== A/B 测试配置项 ==========
HYDE_STRATEGY = "v1"
HAS_ANSWER_MODE = "keyword"
AB_TEST_REPETITIONS = 1

# ========== 可扩展配置项（尚未支持运行时切换）==========
NUM_QUERY_VARIANTS = 2          # 查询变体数量
COARSE_TOP_K = 8                # 粗排候选数量
FINE_TOP_K = 8                  # 精排候选数量
MIN_RELEVANCE_SCORE = 1.0       # 补充检索阈值
RRF_K = 60                      # RRF融合参数
```

---

## 六、推荐优先级

| 优先级 | 机制 | 配置项 | 实现难度 | 预期收益 |
|--------|------|--------|----------|----------|
| **P0** | HyDE 策略 | `HYDE_STRATEGY` | ✅ 已实现 | 高 |
| **P0** | has_answer 模式 | `HAS_ANSWER_MODE` | ✅ 已实现 | 高 |
| **P1** | 查询变体数量 | `NUM_QUERY_VARIANTS` | 低 | 中 |
| **P1** | RRF_K 融合参数 | `RRF_K` | 低 | 中 |
| **P2** | 粗排候选数量 | `COARSE_TOP_K` | 中 | 中 |
| **P2** | 精排候选数量 | `FINE_TOP_K` | 中 | 中 |

---

## 七、核心原则

> **A/B 测试最适合"同一机制的不同实现"（如 v1 vs v2 算法），而非"数据层面的变更"（如索引重建）。**

1. **运行时可切换**：配置变更不应触发索引重建
2. **效果可量化**：不同实现的差异应能通过指标衡量
3. **控制变量**：每次测试仅改变单一变量，确保对比有效性

---

*文档生成时间: 2026-05-13*
*由 LLMRAG A/B 测试系统自动生成*

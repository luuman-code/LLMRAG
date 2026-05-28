# tests/test_hybrid_reference_extractor.py
"""
混合引用提取器测试 - 关键词粗提取 + LLM 精提取（优化版）

优化点：
1. 增强粗提取模式 - 添加更多关键词/正则模式
2. 改进 LLM Prompt - 减少歧义，增加约束
3. 添加结果验证与回退机制 - 当 LLM 失败时回退到粗提取
4. 添加置信度评估 - 判断是否信任 LLM 结果

用法:
    python -m tests.test_hybrid_reference_extractor
"""

import re
import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class KeywordExtractor:
    """
    基于关键词和正则的引用提取器 - 粗提取（增强版）
    """

    # 文档类型关键词
    DOC_TYPE_KEYWORDS = [
        '政策', '规定', '条例', '办法', '制度', '规程', '细则',
        '合同', '协议', '契约',
        '手册', '指南', '说明', '操作指南', '操作说明',
        '报告', '报表', '总结', '年报', '季度报告',
        '法律', '条款', '章程',
        '文件', '文档', '资料',
    ]

    # 章节引用正则模式
    CHAPTER_PATTERNS = [
        (r'第([一二三四五六七八九十百千零\d]+)[条章节款项]', 'zh_number'),
        (r'(\d+\.\d+(?:\.\d+)?)\s*(?:节|章)?', 'dot_number'),
    ]

    # 关键词引用模式 - "关于XXX的规定" 系列
    KEYWORD_PATTERNS_GUANYU = [
        r'关于([^的]+)的规定',
        r'关于([^的]+)的条款',
        r'关于([^的]+)的要求',
        r'关于([^的]+)的内容',
        r'关于([^的]+)的说明',
    ]

    # 关键词引用模式 - 概念+后缀
    KEYWORD_PATTERNS_SUFFIX = [
        r'([^际]+)条款',      # XX条款 -> XX
        r'([^任]+)责任',      # XX责任 -> XX
        r'([^要]+)标准',      # XX标准 -> XX
        r'([^则]+)原则',      # XX原则 -> XX
    ]

    def extract(self, query: str) -> dict:
        """从查询中粗提取引用信息"""
        result = {
            'document_reference': None,
            'chapter_reference': None,
            'keyword_reference': None,
            'confidence': 'low'  # 粗提取默认低置信度
        }

        # 1. 提取章节引用
        chapter_ref, _ = self._extract_chapter_reference(query)
        result['chapter_reference'] = chapter_ref

        # 2. 提取文档引用
        doc_ref, _ = self._extract_document_reference(query)
        result['document_reference'] = doc_ref

        # 3. 提取关键词引用
        keyword_ref, _ = self._extract_keyword_reference(query)
        result['keyword_reference'] = keyword_ref

        # 4. 评估粗提取置信度
        result['confidence'] = self._evaluate_confidence(result, query)

        return result

    def _extract_chapter_reference(self, query: str) -> tuple:
        """提取章节引用"""
        for pattern, pattern_type in self.CHAPTER_PATTERNS:
            match = re.search(pattern, query)
            if match:
                return match.group(), pattern_type
        return None, None

    def _extract_document_reference(self, query: str) -> tuple:
        """提取文档引用"""
        for doc_keyword in self.DOC_TYPE_KEYWORDS:
            pattern = rf'([^\s]+{doc_keyword})'
            match = re.search(pattern, query)
            if match:
                doc = match.group(1)
                # 清理：去除"请查看"等前缀
                doc = re.sub(r'^[请查看查阅]+', '', doc)
                if doc:
                    return doc, 'keyword'
        return None, None

    def _extract_keyword_reference(self, query: str) -> tuple:
        """提取关键词引用"""

        # 模式1："关于XXX的规定" 系列
        for pattern in self.KEYWORD_PATTERNS_GUANYU:
            match = re.search(pattern, query)
            if match:
                keyword = match.group(1).strip()
                if keyword and len(keyword) >= 2:
                    return keyword, 'guanyu'

        # 模式2：概念+后缀（如"违约责任"、"申请条件"）
        for pattern in self.KEYWORD_PATTERNS_SUFFIX:
            match = re.search(pattern, query)
            if match:
                keyword = match.group(1).strip()
                if keyword and len(keyword) >= 2:
                    return keyword, 'suffix'

        # 模式3：如果有章节引用，尝试提取章节后面的概念
        chapter_match = re.search(r'第[一二三四五六七八九十百千零\d]+[条章节款项]([^关于]+)?', query)
        if chapter_match and chapter_match.group(1):
            after = chapter_match.group(1).strip()
            if len(after) >= 2:
                return after, 'post_chapter'

        return None, None

    def _evaluate_confidence(self, result: dict, query: str) -> str:
        """评估粗提取结果的可信度"""
        score = 0

        if result['document_reference']:
            score += 1
        if result['chapter_reference']:
            score += 1
        if result['keyword_reference']:
            score += 1

        # 如果有"关于...的规定"结构，关键词置信度高
        if '关于' in query and '的规定' in query:
            score += 1

        if score >= 3:
            return 'high'
        elif score >= 2:
            return 'medium'
        return 'low'


class HybridReferenceExtractor:
    """
    混合引用提取器（优化版）- 关键词粗提取 + LLM 精提取

    优化点：
    1. 粗提取置信度评估
    2. 智能回退机制 - 根据粗提取置信度决定是否需要 LLM
    3. 结果合并策略 - 信任 LLM 但保留验证
    """

    def __init__(self, llm_router=None):
        self.keyword_extractor = KeywordExtractor()
        self.llm_router = llm_router
        self._llm_client = llm_router.llm if llm_router else None

    def extract(self, query: str) -> dict:
        """混合精提取"""
        # 步骤1：关键词粗提取
        coarse_result = self.keyword_extractor.extract(query)

        # 步骤2：根据置信度决定是否需要 LLM
        if coarse_result['confidence'] == 'high' and coarse_result['keyword_reference']:
            # 粗提取高置信度，但仍然需要后处理
            result = {
                'document_reference': coarse_result['document_reference'],
                'chapter_reference': coarse_result['chapter_reference'],
                'keyword_reference': coarse_result['keyword_reference'],
                'coarse_result': coarse_result,
                'method': 'coarse_high_confidence'
            }
            # 后处理清理
            result = self._post_clean(result, query)
            return result

        # 步骤3：粗提取置信度不够，调用 LLM
        prompt = self._build_prompt(query, coarse_result)
        llm_result = self._call_llm(prompt)

        # 步骤4：合并结果
        return self._merge_results(query, coarse_result, llm_result)

    def _build_prompt(self, query: str, coarse_result: dict) -> str:
        """构建 LLM Prompt"""
        # 粗提取结果
        context_parts = []
        if coarse_result['document_reference']:
            context_parts.append(f"文档引用: {coarse_result['document_reference']}")
        if coarse_result['chapter_reference']:
            context_parts.append(f"章节引用: {coarse_result['chapter_reference']}")
        if coarse_result['keyword_reference']:
            context_parts.append(f"关键词引用: {coarse_result['keyword_reference']}")

        context_str = "；".join(context_parts) if context_parts else "无"

        prompt = f"""从以下查询中提取文档引用、章节引用和关键词引用。

查询：{query}
已知提取：{context_str}

提取规则：
- document_reference：文档名称，如"社保政策"、"购房合同"
- chapter_reference：章节编号，如"第3章"、"第5条"、"1.2.3节"
- keyword_reference：核心概念，如"申请条件"、"违约责任"、"材料要求"

注意：
1. 参考已知提取，补充或纠正
2. 关键词应为简洁概念（2-6字）
3. 直接输出JSON：{{"doc":"...","chap":"...","key":"..."}}"""
        return prompt

    def _call_llm(self, prompt: str) -> dict:
        """调用 LLM"""
        try:
            raw_response = self._llm_client.generate(
                prompt=prompt,
                model='qwen2.5:1.5b-instruct-q4_K_M'
            )
            return self._parse_response(raw_response)
        except Exception as e:
            return {'doc': None, 'chap': None, 'key': None, 'error': str(e)}

    def _parse_response(self, raw_response: str) -> dict:
        """解析 LLM 响应"""
        import re
        # 提取 JSON
        match = re.search(r'\{[\s\S]*\}', raw_response or '')
        if not match:
            return {'doc': None, 'chap': None, 'key': None, 'error': 'no_json'}

        try:
            data = json.loads(match.group())
            return {
                'doc': data.get('doc') or data.get('document_reference'),
                'chap': data.get('chap') or data.get('chapter_reference'),
                'key': data.get('key') or data.get('keyword_reference'),
            }
        except json.JSONDecodeError:
            return {'doc': None, 'chap': None, 'key': None, 'error': 'json_decode_error'}

    def _merge_results(self, query: str, coarse: dict, llm: dict) -> dict:
        """合并粗提取和 LLM 结果"""
        # 如果 LLM 返回有效结果，使用 LLM
        if llm.get('doc') or llm.get('chap') or llm.get('key'):
            result = {
                'document_reference': llm['doc'],
                'chapter_reference': llm['chap'],
                'keyword_reference': llm['key'],
                'coarse_result': coarse,
                'method': 'llm_refined'
            }
        else:
            # LLM 失败，回退到粗提取
            result = {
                'document_reference': coarse['document_reference'],
                'chapter_reference': coarse['chapter_reference'],
                'keyword_reference': coarse['keyword_reference'],
                'coarse_result': coarse,
                'method': 'coarse_fallback'
            }

        # 后处理：清理结果
        result = self._post_clean(result, query)
        return result

    def _post_clean(self, result: dict, query: str) -> dict:
        """后处理清理结果"""
        # 清理 document_reference
        if result['document_reference']:
            doc = result['document_reference']
            doc = re.sub(r'^[请查看查阅]+', '', doc)
            doc = re.sub(r'[第条章节][一二三四五六七八九十百千零\d]+', '', doc)
            doc = doc.strip()
            result['document_reference'] = doc if doc else None

        # 清理 keyword_reference
        if result['keyword_reference']:
            key = result['keyword_reference']

            # 移除"关于"前缀
            key = re.sub(r'^[关于按照依据]+', '', key)

            # 移除 document_reference 部分（如果 key 以 doc 开头）
            if result['document_reference'] and key.startswith(result['document_reference']):
                key = key[len(result['document_reference']):]

            # 移除章节编号（如"第5条"、"第3章"）- 使用完整模式
            key = re.sub(r'^[第][一二三四五六七八九十百千零\d]+[条章节]', '', key)

            # 移除"的规定"、"的条款"等后缀
            key = re.sub(r'的(规定|条款|要求|内容|说明|标准|原则|责任)$', '', key)

            key = key.strip()
            result['keyword_reference'] = key if key else None

        return result


def test_coarse_extraction():
    """测试粗提取"""
    print("\n" + "=" * 60)
    print("测试 1: 增强版粗提取")
    print("=" * 60)

    extractor = KeywordExtractor()

    test_cases = [
        "XX政策文件第3章关于申请条件的规定",
        "YY合同第5条违约责任条款",
        "请查看签证申请政策1.2.3节关于材料要求的内容",
        "设备操作手册中关于维护保养的步骤说明",
        "年度报表中关于营收数据的统计",
    ]

    for query in test_cases:
        result = extractor.extract(query)
        print(f"\n查询: {query}")
        print(f"  粗提取 -> doc: {result['document_reference']}, chap: {result['chapter_reference']}, key: {result['keyword_reference']}")
        print(f"  置信度: {result['confidence']}")

    print("\n✅ 粗提取测试完成")


def test_hybrid_extraction():
    """测试混合精提取（优化版）"""
    print("\n" + "=" * 60)
    print("测试 2: 混合精提取（优化版）")
    print("=" * 60)

    try:
        from retrieval.llm_router import LLMRouter

        llm_router = LLMRouter()
        hybrid = HybridReferenceExtractor(llm_router=llm_router)

        test_cases = [
            "XX政策文件第3章关于申请条件的规定",
            "YY合同第5条违约责任条款",
            "请查看签证申请政策1.2.3节关于材料要求的内容",
            "设备操作手册中关于维护保养的步骤说明",
            "年度报表中关于营收数据的统计",
        ]

        for query in test_cases:
            result = hybrid.extract(query)
            print(f"\n查询: {query}")
            print(f"  结果: doc={result['document_reference']}, chap={result['chapter_reference']}, key={result['keyword_reference']}")
            print(f"  方法: {result['method']}")

        print("\n✅ 混合精提取测试完成")

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")


def test_comparison():
    """对比测试"""
    print("\n" + "=" * 60)
    print("测试 3: 效果对比")
    print("=" * 60)

    try:
        from retrieval.llm_router import LLMRouter

        llm_router = LLMRouter()
        coarse_ext = KeywordExtractor()
        hybrid = HybridReferenceExtractor(llm_router=llm_router)

        expected = [
            {"query": "XX政策文件第3章关于申请条件的规定",
             "doc_ref": "XX政策文件", "chapter_ref": "第3章", "keyword_ref": "申请条件"},
            {"query": "YY合同第5条违约责任条款",
             "doc_ref": "YY合同", "chapter_ref": "第5条", "keyword_ref": "违约责任"},
            {"query": "请查看签证申请政策1.2.3节关于材料要求的内容",
             "doc_ref": "签证申请政策", "chapter_ref": "1.2.3节", "keyword_ref": "材料要求"},
            {"query": "设备操作手册中关于维护保养的步骤说明",
             "doc_ref": "设备操作手册", "chapter_ref": None, "keyword_ref": "维护保养"},
            {"query": "年度报表中关于营收数据的统计",
             "doc_ref": "年度报表", "chapter_ref": None, "keyword_ref": "营收数据"},
        ]

        coarse_correct = 0
        llm_correct = 0
        hybrid_correct = 0
        total = len(expected)

        print("\n{:<50} {:^10} {:^10} {:^10}".format("查询", "粗提取", "纯LLM", "混合"))
        print("-" * 85)

        for tc in expected:
            query = tc["query"]

            # 粗提取
            coarse_result = coarse_ext.extract(query)
            coarse_ok = (coarse_result['chapter_reference'] == tc['chapter_ref'] and
                        coarse_result['keyword_reference'] == tc['keyword_ref'])

            # 纯LLM
            llm_decision = llm_router.route(query)
            llm_ok = (llm_decision.chapter_reference == tc['chapter_ref'] and
                     llm_decision.keyword_reference == tc['keyword_ref'])

            # 混合
            hyb_result = hybrid.extract(query)
            hyb_ok = (hyb_result['chapter_reference'] == tc['chapter_ref'] and
                     hyb_result['keyword_reference'] == tc['keyword_ref'])

            if coarse_ok: coarse_correct += 1
            if llm_ok: llm_correct += 1
            if hyb_ok: hybrid_correct += 1

            c_s = "✅" if coarse_ok else "❌"
            l_s = "✅" if llm_ok else "❌"
            h_s = "✅" if hyb_ok else "❌"

            print(f"{query[:47]:<50} {c_s:^10} {l_s:^10} {h_s:^10}")

        print("\n" + "-" * 85)
        print("\n准确率统计:")
        print(f"  粗提取:    {coarse_correct}/{total} ({coarse_correct*100//total}%)")
        print(f"  纯LLM:    {llm_correct}/{total} ({llm_correct*100//total}%)")
        print(f"  混合:      {hybrid_correct}/{total} ({hybrid_correct*100//total}%)")

        methods = [("粗提取", coarse_correct), ("纯LLM", llm_correct), ("混合", hybrid_correct)]
        best = max(methods, key=lambda x: x[1])
        print(f"\n🏆 最佳方法: {best[0]} ({best[1]}/{total})")

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")


def test_detailed_analysis():
    """详细分析"""
    print("\n" + "=" * 60)
    print("测试 4: 详细分析")
    print("=" * 60)

    try:
        from retrieval.llm_router import LLMRouter

        llm_router = LLMRouter()
        coarse_ext = KeywordExtractor()
        hybrid = HybridReferenceExtractor(llm_router=llm_router)

        test_cases = [
            "XX政策文件第3章关于申请条件的规定",
            "YY合同第5条违约责任条款",
            "请查看签证申请政策1.2.3节关于材料要求的内容",
        ]

        for query in test_cases:
            print(f"\n{'='*50}")
            print(f"查询: {query}")

            # 粗提取
            coarse = coarse_ext.extract(query)
            print(f"\n[粗提取]")
            print(f"  doc: {coarse['document_reference']}")
            print(f"  chap: {coarse['chapter_reference']}")
            print(f"  key: {coarse['keyword_reference']}")
            print(f"  置信度: {coarse['confidence']}")

            # 混合
            result = hybrid.extract(query)
            print(f"\n[最终结果]")
            print(f"  doc: {result['document_reference']}")
            print(f"  chap: {result['chapter_reference']}")
            print(f"  key: {result['keyword_reference']}")
            print(f"  方法: {result['method']}")

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")


def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     混合引用提取器（优化版）                               ║
    ╠══════════════════════════════════════════════════════════════╣
    ║ 优化点：                                                   ║
    ║ 1. 增强粗提取模式 - 更多关键词/正则                       ║
    ║ 2. 置信度评估 - 高置信度时跳过 LLM                       ║
    ║ 3. 智能回退 - LLM 失败时回退到粗提取                      ║
    ║ 4. 结果清理 - 后处理验证和清理                           ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    try:
        test_coarse_extraction()
        test_hybrid_extraction()
        test_comparison()
        test_detailed_analysis()

        print("\n" + "=" * 60)
        print("🎉 所有测试完成!")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\n\n⚠️  测试被用户中断")
    except Exception as e:
        print(f"\n\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

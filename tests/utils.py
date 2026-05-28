def estimate_tokens(text: str) -> int:
    """估算 token 数量（中英文混合）"""
    # 粗略估算：中文约 1.5 token/字符，英文约 0.25 token/字符
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return int(chinese_chars * 1.5 + other_chars * 0.25)

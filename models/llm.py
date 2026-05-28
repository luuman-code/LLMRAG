# models/llm.py
import os
import requests
import time
from typing import Iterator, Optional
from dataclasses import dataclass
from config import model_config

# 确保 localhost 不使用代理（模块级别设置，在任何 Session 创建之前）
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
# 全局禁用代理读取
requests.trust_env = False


@dataclass
class LLMResponse:
    """LLM 响应，包含响应文本和耗时信息"""
    text: str
    latency_ms: float
    model: str


class LLMClient:
    """LLM client for Ollama API."""

    def __init__(self, base_url: str = model_config.OLLAMA_BASE_URL):
        self.base_url = base_url
        # 创建不使用代理的 session
        self.session = requests.Session()
        self.session.trust_env = False  # 不读取环境变量中的代理配置
        # 明确设置不使用代理
        self.session.proxies = {'http': None, 'https': None, 'all': None}

    def generate(self, prompt: str, model: str = model_config.LARGE_MODEL) -> str:
        """Generate a response from the LLM."""
        start_time = time.perf_counter()
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.5
            }
        }
        try:
            # 明确传入 proxies=None 确保不使用代理
            response = self.session.post(url, json=payload, timeout=180, proxies=None)
            response.raise_for_status()
            latency_ms = (time.perf_counter() - start_time) * 1000
            return response.json().get("response", "")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"LLM generation failed: {e}")

    def generate_with_timing(self, prompt: str, model: str = model_config.LARGE_MODEL) -> LLMResponse:
        """Generate a response from the LLM with timing information."""
        start_time = time.perf_counter()
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.5
            }
        }
        try:
            response = self.session.post(url, json=payload, timeout=120)
            response.raise_for_status()
            latency_ms = (time.perf_counter() - start_time) * 1000
            text = response.json().get("response", "")
            return LLMResponse(text=text, latency_ms=latency_ms, model=model)
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"LLM generation failed: {e}")

    def generate_stream(self, prompt: str, model: str = model_config.LARGE_MODEL) -> Iterator[str]:
        """Generate a streaming response from the LLM."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True
        }
        try:
            response = self.session.post(url, json=payload, timeout=120, stream=True)
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    data = line.decode('utf-8')
                    if data.startswith("data: "):
                        data = data[6:]
                    import json
                    chunk = json.loads(data)
                    if "response" in chunk:
                        yield chunk["response"]
                    if chunk.get("done", False):
                        break
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"LLM streaming generation failed: {e}")

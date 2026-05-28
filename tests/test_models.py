# tests/test_models.py
import pytest
from models.llm import LLMClient
from config import model_config


class TestLLMClient:
    """Tests for LLMClient."""

    def setup_method(self):
        self.client = LLMClient(base_url=model_config.OLLAMA_BASE_URL)

    def test_initialization(self):
        """Test client initialization."""
        assert self.client.base_url == model_config.OLLAMA_BASE_URL

    def test_generate_invalid_model(self):
        """Test generate with invalid model."""
        with pytest.raises(RuntimeError):
            self.client.generate("test", model="nonexistent_model")

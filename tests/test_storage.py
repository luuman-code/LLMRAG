# tests/test_storage.py
import pytest
import tempfile
import os
from storage.text_splitter import TextSplitter
from config import rag_config


class TestTextSplitter:
    """Tests for TextSplitter."""

    def setup_method(self):
        self.splitter = TextSplitter(
            chunk_size=rag_config.CHUNK_SIZE,
            chunk_overlap=rag_config.CHUNK_OVERLAP
        )

    def test_split_text_basic(self):
        """Test basic text splitting."""
        text = "Hello world. This is a test. " * 100
        chunks = self.splitter.split_text(text)
        assert len(chunks) > 1
        assert all(isinstance(c, str) for c in chunks)

    def test_split_text_empty(self):
        """Test splitting empty text."""
        chunks = self.splitter.split_text("")
        assert chunks == []

    def test_split_text_short(self):
        """Test splitting text shorter than chunk size."""
        text = "Short text"
        chunks = self.splitter.split_text(text)
        assert len(chunks) == 1
        assert chunks[0] == "Short text"

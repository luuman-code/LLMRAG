# storage/document_loader.py
import os
from typing import List
from dataclasses import dataclass


@dataclass
class Document:
    """Simple document container."""
    content: str
    metadata: dict


class DocumentLoader:
    """Load documents from various file formats."""

    def __init__(self):
        self.supported_formats = {'.pdf', '.txt', '.md', '.docx'}

    def load(self, file_path: str) -> List[Document]:
        """Load a document from file.

        Args:
            file_path: Path to the document file.

        Returns:
            List containing a single Document with content and metadata.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {ext}")

        if ext == '.pdf':
            content = self._load_pdf(file_path)
        elif ext == '.txt':
            content = self._load_txt(file_path)
        elif ext == '.md':
            content = self._load_md(file_path)
        elif ext == '.docx':
            content = self._load_docx(file_path)

        return [Document(
            content=content,
            metadata={"source": file_path, "format": ext}
        )]

    def _load_pdf(self, file_path: str) -> str:
        """Load PDF file."""
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n".join(text_parts)

    def _load_txt(self, file_path: str) -> str:
        """Load text file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()

    def _load_md(self, file_path: str) -> str:
        """Load markdown file."""
        return self._load_txt(file_path)

    def _load_docx(self, file_path: str) -> str:
        """Load DOCX file."""
        from docx import Document as DocxDocument
        doc = DocxDocument(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)

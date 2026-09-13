"""
Neural Network Text Parser for Terms of Service Analysis
Parses Times New Roman 12pt PDFs with bold headers into structured format
ready for neural network processing.
"""

import pdfplumber
import numpy as np
import pandas as pd
from typing import Optional, Union
from dataclasses import dataclass
from enum import Enum
import re


class TokenType(Enum):
    """Types of text elements in the document."""
    HEADER = "header"
    SUBHEADER = "subheader"
    BODY = "body"
    LIST_ITEM = "list_item"
    FOOTER = "footer"
    PAGE_NUMBER = "page_number"
    TABLE = "table"


@dataclass
class TextElement:
    """Represents a single text element with metadata."""
    text: str
    text_type: TokenType
    font_size: float
    font_weight: str
    font_family: str
    page_number: int
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Union[str, float, int]]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "text_type": self.text_type.value,
            "font_size": self.font_size,
            "font_weight": self.font_weight,
            "font_family": self.font_family,
            "page_number": self.page_number,
            "confidence": self.confidence
        }


class NeuralNetTextParser:
    """
    Parser for Terms of Service PDFs optimized for neural network input.

    Features:
    - Extracts text with font metadata (size, weight, family)
    - Identifies document structure (headers, body, lists)
    - Handles Times New Roman 12pt formatting
    - Outputs numpy arrays ready for neural network processing
    """

    def __init__(self) -> None:
        self.text_elements: list[TextElement] = []
        self.metadata: dict[str, Union[str, int | None]] = {
            "total_pages": 0,
            "total_paragraphs": 0,
            "document_type": None,
            "extraction_timestamp": None
        }

    def parse_pdf(self, pdf_path: str) -> list[TextElement]:
        """
        Parse a PDF file and extract structured text elements.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of TextElement objects with metadata
        """
        self.text_elements = []

        with pdfplumber.open(pdf_path) as pdf:
            self.metadata["total_pages"] = len(pdf.pages)

            for page_num, page in enumerate(pdf.pages, start=1):
                self._process_page(page, page_num)

        self.metadata["total_paragraphs"] = len(self.text_elements)
        self._classify_document_type()

        return self.text_elements

    def _process_page(self, page, page_number: int) -> None:
        """Process a single PDF page."""
        # Extract text with formatting information
        words = page.extract_words(
            x_tolerance=3,
            y_tolerance=3,
            keep_blank_chars=True
        )

        # Group words into paragraphs
        paragraphs = self._group_into_paragraphs(words)

        for para_words in paragraphs:
            if not para_words:
                continue

            text_element = self._analyze_paragraph(para_words, page_number)
            if text_element:
                self.text_elements.append(text_element)

    def _group_into_paragraphs(self, words: list[dict]) -> list[list[dict]]:
        """Group words into paragraphs based on vertical spacing."""
        if not words:
            return []

        paragraphs = []
        current_paragraph = []
        current_y = words[0]["top"]
        y_threshold = 8.0  # Points of vertical space to start new paragraph

        for word in words:
            word_y = word["top"]

            if abs(word_y - current_y) > y_threshold:
                if current_paragraph:
                    paragraphs.append(current_paragraph)
                current_paragraph = [word]
                current_y = word_y
            else:
                current_paragraph.append(word)

        if current_paragraph:
            paragraphs.append(current_paragraph)

        return paragraphs

    def _analyze_paragraph(self, words: list[dict], page_number: int) -> Optional[TextElement]:
        """Analyze a paragraph and create TextElement."""
        # Combine words into text
        text = " ".join([w["text"] for w in words])

        if not text.strip():
            return None

        # Get font metrics from first word
        font_info = self._get_font_metrics(words[0])

        # Determine text type
        text_type = self._classify_text(
            text,
            font_info["size"],
            font_info["weight"]
        )

        return TextElement(
            text=text.strip(),
            text_type=text_type,
            font_size=font_info["size"],
            font_weight=font_info["weight"],
            font_family=font_info["family"],
            page_number=page_number,
            confidence=font_info["confidence"]
        )

    def _get_font_metrics(self, word: dict) -> dict:
        """Extract font metrics from a word."""
        return {
            "size": float(word.get("size", 12.0)),  # Always float
            "weight": self._classify_weight(word.get("upright", False)),  # Always str
            "family": "Times New Roman" if "Times" in word.get("fontname", "") else "Unknown",  # Always str
            "confidence": 1.0  # Always float (literal)
        }

    def _classify_weight(self, is_upright: bool) -> str:
        """Classify font weight based on upright property."""
        if is_upright:
            return "bold"
        return "normal"

    def _classify_text(self, text: str, font_size: float, weight: str) -> TokenType:
        """Classify text into appropriate type."""
        text = text.strip()

        # Page numbers
        if self._is_page_number(text):
            return TokenType.PAGE_NUMBER

        # Headers: bold and/or larger font
        if weight == "bold" or font_size > 13.0:
            if font_size > 14.0:
                return TokenType.HEADER
            return TokenType.SUBHEADER

        # List items
        if self._is_list_item(text):
            return TokenType.LIST_ITEM

        # Default to body text
        return TokenType.BODY

    def _is_page_number(self, text: str) -> bool:
        """Check if text is a page number."""
        if re.match(r"^\d+$", text.strip()):
            return True
        if re.match(r"^\d+\s*/\s*\d+$", text.strip()):
            return True
        return False

    def _is_list_item(self, text: str) -> bool:
        """Check if text is a list item."""
        bullet_patterns = [
            r"^[•·∙◦●○■□▪▫►◄]",  # Bullet characters
            r"^\d+\.\s",  # 1. Item
            r"^[a-zA-Z]\)\s",  # a) Item
            r"^[-*]\s",  # - Item
        ]

        for pattern in bullet_patterns:
            if re.match(pattern, text):
                return True
        return False

    def _classify_document_type(self) -> None:
        """Classify the type of legal document."""
        first_heading = None
        for elem in self.text_elements:
            if elem.text_type == TokenType.HEADER:
                first_heading = elem.text
                break

        if first_heading:
            if "privacy" in first_heading.lower():
                self.metadata["document_type"] = "privacy_policy"
            elif "terms of service" in first_heading.lower() or "tos" in first_heading.lower():
                self.metadata["document_type"] = "terms_of_service"
            elif "cookie" in first_heading.lower():
                self.metadata["document_type"] = "cookie_policy"
            else:
                self.metadata["document_type"] = "legal_document"

    def to_numpy_arrays(self) -> dict[str, Union[np.ndarray, dict]]:
        """
        Convert parsed text to numpy arrays for neural network input.

        Returns:
            Dictionary with numpy arrays:
            - 'texts': Array of text content
            - 'labels': Array of text type labels (encoded)
            - 'features': Array of text features (font size, weight, etc.)
            - 'metadata': Dictionary of document metadata
        """
        if not self.text_elements:
            return {
                "texts": np.array([]),
                "labels": np.array([]),
                "features": np.array([])
            }

        texts = np.array([elem.text for elem in self.text_elements])
        labels = np.array([elem.text_type.value for elem in self.text_elements])

        # Create feature matrix
        features = np.zeros((len(self.text_elements), 5))
        for i, elem in enumerate(self.text_elements):
            features[i] = [
                elem.font_size,           # Feature 0: font size
                1.0 if elem.font_weight == "bold" else 0.0,  # Feature 1: bold
                elem.page_number,         # Feature 2: page number
                len(elem.text),           # Feature 3: text length
                1.0 if elem.font_family == "Times New Roman" else 0.0  # Feature 4: font family
            ]

        return {
            "texts": texts,
            "labels": labels,
            "features": features,
            "metadata": self.metadata
        }

    def get_structured_output(self) -> dict[str, Union[list[dict], dict]]:
        """Get structured output ready for neural network training."""
        return {
            "elements": [elem.to_dict() for elem in self.text_elements],
            "metadata": self.metadata,
            "summary": {
                "total_elements": len(self.text_elements),
                "headers": sum(1 for e in self.text_elements if e.text_type == TokenType.HEADER),
                "subheaders": sum(1 for e in self.text_elements if e.text_type == TokenType.SUBHEADER),
                "body_paragraphs": sum(1 for e in self.text_elements if e.text_type == TokenType.BODY),
                "list_items": sum(1 for e in self.text_elements if e.text_type == TokenType.LIST_ITEM),
            }
        }


def parse_to_dataframe(pdf_path: str) -> pd.DataFrame:
    """
    Parse PDF and return as pandas DataFrame.

    Args:
        pdf_path: Path to PDF file

    Returns:
        DataFrame with text and metadata columns
    """
    parser = NeuralNetTextParser()
    elements = parser.parse_pdf(pdf_path)

    df = pd.DataFrame([elem.to_dict() for elem in elements])
    return df


if __name__ == "__main__":
    """Example usage."""
    import sys
    import json

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]

        # Parse the PDF
        parser = NeuralNetTextParser()
        elements = parser.parse_pdf(pdf_path)

        # Get structured output
        output = parser.get_structured_output()

        # Print results
        print(json.dumps(output, indent=2, default=str))
    else:
        print("Usage: python neural_net_text_parser.py <path_to_pdf>")

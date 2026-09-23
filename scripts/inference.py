#!/usr/bin/env python3
"""
Security Risk Detection - Inference Script

Use this script to detect security risks in new ToS documents using the fine-tuned model.

Example usage:
    python inference.py --pdf ./tos_document.pdf

Or process multiple PDFs:
    python inference.py --batch ./dataset/input/
"""

import sys
import json
import torch
import pdfplumber
from pathlib import Path
from typing import Dict, List, Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class RiskClassifier:
    """Risk classifier that loads and manages the fine-tuned model."""

    def __init__(self, model_path: str = "./fine_tuned_model", device: str = "auto") -> None:
        """Initialize the risk classifier."""
        print(f"Loading fine-tuned model from {model_path}...")

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)

        # Define category mapping
        self._category_map = {
            0: "data_collection",
            1: "lack_of_ownership",
            2: "malicious_protection",
            3: "warranty_voiding",
            4: "tiered_restrictions"
        }

    def analyze_text(
        self,
        text: str,
        max_length: int = 512
    ) -> Dict[str, float]:
        """Analyze a single text segment for security risks."""

        # Tokenize and pad input
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        # Run inference

        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=False  # Reduce memory usage
            )

            predictions = outputs.logits.argmax(dim=1).item()
            confidence = torch.softmax(outputs.logits, dim=1)[0][predictions].item()

        # Map prediction to category name
        category_name = self._category_map.get(predictions, "unknown")

        return {
            "category": category_name,
            "confidence": confidence,
            "is_risky": confidence > 0.5
        }

    def get_recommendation(self, risk_score: float) -> str:
        """Generate risk-based recommendation."""

        if risk_score < 0.2:
            return "Low risk - Document appears user-friendly"
        elif risk_score < 0.4:
            return "Moderate risk - Review specific clauses identified"
        elif risk_score < 0.6:
            return "High risk - Significant security concerns detected. Legal review recommended"
        else:
            return "Critical risk - Major user rights violations detected. Immediate action needed"


class PDFAnalyzer:
    """Analyzer for processing ToS PDF files for security risks."""

    def __init__(self, classifier: RiskClassifier) -> None:
        """Initialize the PDF analyzer with a trained classifier."""
        self.classifier = classifier

    def analyze_pdf(
        self,
        pdf_path: str
    ) -> Dict[str, any]:
        """Analyze a PDF file for security risks."""

        results: List[Dict] = []
        total_risk_score: float = 0.0

        try:
            with pdfplumber.open(pdf_path) as pdf:
                # Process each page
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""

                    if not text.strip():
                        continue

                    # Process paragraphs
                    paragraphs = text.split('\n')

                    for para in paragraphs:
                        if len(para.strip()) < 30:
                            continue

                        result = self.classifier.analyze_text(
                            text=para.strip()
                        )

                        result["page"] = page_num
                        results.append(result)

                        total_risk_score += result["confidence"]

        except Exception as e:
            return {"error": str(e)}

        # Calculate overall risk score
        avg_risk = total_risk_score / len(results) if results else 0.0

        # Categorize document by highest risk category found
        dominant_risks = [r for r in results if r["confidence"] > 0.3]

        return {
            "pdf_path": pdf_path,
            "total_paragraphs": len(results),
            "high_risk_fragments": sum(1 for r in results if r["is_risky"]),
            "overall_risk_score": round(avg_risk, 2),
            "dominant_risks": dominant_risks[:3],  # Top 3 risks
            "recommendation": self.classifier.get_recommendation(avg_risk)
        }


def load_classifier(model_path: str = "./fine_tuned_model", device: str = "auto") -> RiskClassifier:
    """Load and initialize the risk classifier."""

    classifier = RiskClassifier(model_path=model_path, device=device)
    return classifier


def main():
    """Main inference entry point."""

    import argparse

    parser = argparse.ArgumentParser(description="Detect security risks in ToS documents")
    parser.add_argument("--pdf", type=str, default=None, help="Single PDF file to analyze")
    parser.add_argument("--batch", type=str, default=None, help="Directory of PDF files")
    parser.add_argument("--model", type=str, default="./fine_tuned_model", help="Model path")
    parser.add_argument("--output", type=str, default="./analysis_results.json", help="Output file")

    args = parser.parse_args()

    # Validate model path
    if not Path(args.model).exists():
        print(f"❌ Model not found at {args.model}")
        print("Please train the model first using: scripts/train_model.py")
        sys.exit(1)

    # Load classifier
    classifier = load_classifier(model_path=args.model)

    if args.pdf:
        # Single file analysis
        print(f"\nAnalyzing: {args.pdf}")
        analyzer = PDFAnalyzer(classifier=classifier)
        result = analyzer.analyze_pdf(args.pdf)

    elif args.batch:
        # Batch analysis
        batch_dir = Path(args.batch)
        if not batch_dir.exists():
            print(f"❌ Directory not found: {batch_dir}")
            sys.exit(1)

        pdf_files = list(batch_dir.glob("*.pdf"))

        if not pdf_files:
            print(f"❌ No PDF files found in {args.batch}")
            sys.exit(1)

        print(f"\nProcessing {len(pdf_files)} PDF files...")
        results: List[Dict] = []

        for i, pdf_path in enumerate(sorted(pdf_files), 1):
            analyzer = PDFAnalyzer(classifier=classifier)
            result = analyzer.analyze_pdf(str(pdf_path))
            result["filename"] = pdf_path.name

            if "error" not in result:
                print(f"[{i}/{len(pdf_files)}] {pdf_path.name}: Risk Score = {result['overall_risk_score']}")
            else:
                print(f"[{i}/{len(pdf_files)}] ERROR: {result['error']}")

            results.append(result)

    else:
        # No input provided - show usage
        print("=" * 60)
        print("Security Risk Detection - Inference Script")
        print("=" * 60)
        print("\nUsage:")
        print("  python inference.py --pdf ./tos_document.pdf")
        print("  python inference.py --batch ./dataset/input/")
        print("\nModel categories detected:")
        for idx, name in enumerate([
            "Data Collection for AI Training",
            "Lack of User Ownership",
            "Malicious Self-Interest Protection",
            "Warranty Voiding Due to Self-Service",
            "Severe Tiered Subscription Restrictions"
        ], 1):
            print(f"  {idx}. {name}")

    # Save results if analysis was performed
    if args.pdf or args.batch:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print(f"\nResults saved to: {args.output}")

    print("=" * 60)


if __name__ == "__main__":
    main()

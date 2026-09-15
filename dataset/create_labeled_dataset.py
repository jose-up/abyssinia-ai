#!/usr/bin/env python3
"""
ToS Security Risk Detection Dataset Creator

This script processes Terms of Service documents and labels them according to
the 5 risk categories identified in the diagram.
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from pdfplumber import PDF


class ToSAnnotationPipeline:
    """Pipeline for creating labeled ToS dataset based on security risk categories."""
    
    # Risk categories from the diagram
    RISK_CATEGORIES = {
        "data_collection": {
            "name": "Data collection for AI-model training",
            "patterns": [
                r"collect.*for.*training|train.*ai|machine.*learning.*model|build.*model",
                r"data.*collection|user.*data.*collected|gather.*information",
                r"personal.*data|profile.*data|usage.*data",
            ],
            "severity": "high",  # Data privacy concern
        },
        "lack_of_ownership": {
            "name": "Lack of user ownership", 
            "patterns": [
                r"you.*do.*not.*own|no.*ownership|license.*use|all.*rights.*reserved",
                r"content.*belongs.*to.*us|we.*retain.*rights|copyright.*user.*content",
                r"terms.*of.*service.*apply|bound.*by.*these.*terms",
            ],
            "severity": "high",  # User rights concern
        },
        "malicious_protection": {
            "name": "Malicious protection of company's self-interest",
            "patterns": [
                r"indemnify|hold.*harmless|liability.*company|warranty.*disclaim",
                r"limit.*liability|responsibility.*limited|exempt.*from",
                r"arbitration|required|class.*action.*waiver",
            ],
            "severity": "critical",  # Self-serving terms
        },
        "warranty_voiding": {
            "name": "Warranty voiding due to user self-service",
            "patterns": [
                r"warranty.*void|self.*service.*voids|damages.*not.*covered",
                r"standard.*support|no.*warranty|as.*is.*basis",
                r"accidental.*damage|normal.*wear.*tear|malfunction.*covered",
            ],
            "severity": "medium",  # Service limitations
        },
        "tiered_restrictions": {
            "name": "Severe restrictions due to tiered subscription model",
            "patterns": [
                r"premium.*feature|subscription.*required|free.*trial.*ends",
                r"upgrade.*needed|downgrade.*restricted|access.*denied",
                r"minimum.*charge|processing.*fee|late.*payment.*penalty",
            ],
            "severity": "medium",  # Business restrictions
        },
    }

    def __init__(self, output_dir: str = "./dataset/labeled"):
        """Initialize the annotation pipeline."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_entries: List[Dict] = []
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text content from PDF file."""
        try:
            with PDF(pdf_path) as pdf:
                texts = []
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    texts.append(text)
                return "\n".join(texts)
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return ""
    
    def classify_risks(self, text: str) -> Dict[str, bool]:
        """Classify text into risk categories."""
        text_lower = text.lower()
        classifications = {category: False for category in self.RISK_CATEGORIES.keys()}
        
        # Normalize patterns
        normalized_patterns = {}
        for category, config in self.RISK_CATEGORIES.items():
            normalized_patterns[category] = []
            for pattern in config["patterns"]:
                try:
                    compiled = re.compile(pattern, re.IGNORECASE)
                    normalized_patterns[category].append(compiled)
                except re.error:
                    pass
        
        # Check each category
        for category, patterns in normalized_patterns.items():
            for pattern in patterns:
                if pattern.search(text_lower):
                    classifications[category] = True
                    break
        
        return classifications
    
    def generate_labels(self, text: str) -> Dict[str, any]:
        """Generate comprehensive labels for a document section."""
        classifications = self.classify_risks(text)
        
        # Calculate risk score based on categories found
        risk_score = 0
        risk_factors = []
        
        for category, is_present in classifications.items():
            if is_present:
                config = self.RISK_CATEGORIES[category]
                risk_score += 10 if config["severity"] == "medium" else 25
                risk_factors.append({
                    "category": category,
                    "name": config["name"],
                    "severity": config["severity"],
                })
        
        # Add text to the labels
        text_preview = text[:200] + "..." if len(text) > 200 else text
        
        return {
            "classifications": classifications,
            "risk_score": min(risk_score, 100),
            "risk_factors": risk_factors,
            "is_high_risk": risk_score >= 50,
            "text_preview": text_preview,
        }
    
    def process_pdf_file(self, pdf_path: str) -> List[Dict]:
        """Process a single PDF and extract labeled segments."""
        full_text = self.extract_text_from_pdf(pdf_path)
        
        if not full_text:
            return []
        
        # Split text into paragraphs for labeling
        paragraphs = re.split(r'[\n]{3,}', full_text.strip())
        
        labels_list = []
        
        for para in paragraphs:
            if len(para.strip()) < 50:
                continue
            
            labels = self.generate_labels(para)
            
            labels["source_file"] = os.path.basename(pdf_path)
            labels_list.append(labels)
        
        return labels_list
    
    def process_directory(self, pdf_dir: str, output_format: str = "parquet") -> List[str]:
        """Process all PDFs in a directory."""
        pdf_dir = Path(pdf_dir)
        
        if not pdf_dir.exists():
            raise FileNotFoundError(f"Directory not found: {pdf_dir}")
        
        labeled_data = []
        
        # Find all PDF files
        for pdf_path in sorted(pdf_dir.glob("**/*.pdf")):
            print(f"Processing: {pdf_path}")
            
            labels = self.process_pdf_file(str(pdf_path))
            labeled_data.extend(labels)
        
        # Save to different formats
        self._save_dataset(
            data=labeled_data, 
            output_format=output_format,
            sample=False
        )
        
        return [str(self.output_dir / f"{output_format.lower()}_sample.parquet")]
    
    def _save_dataset(self, data: List[Dict], output_format: str, sample: bool = False) -> None:
        """Save dataset in specified format."""
        import pandas as pd
        
        if not data:
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(data)
        
        # Save based on format
        if output_format == "json":
            save_path = self.output_dir / f"{output_format}_sample.json" if sample else self.output_dir / "dataset.parquet"
            df.to_json(save_path, orient="records", indent=2)
            
        elif output_format == "parquet":
            # For parquet, just save to file system (need pyarrow installed)
            save_path = self.output_dir / f"{output_format}_sample.parquet" if sample else self.output_dir / "dataset.parquet"
            df.to_parquet(save_path, index=False)
            
        elif output_format == "csv":
            save_path = self.output_dir / f"{output_format}_sample.csv" if sample else self.output_dir / "dataset.csv"
            df.to_csv(save_path, index=False)
    
    def create_sample_for_testing(self, num_samples: int = 10) -> List[str]:
        """Create a small sample dataset for testing."""
        # This would use existing labeled data or generate synthetic samples
        # For now, create a minimal test structure
        
        sample_data = []
        
        # Example entry for each category
        for category_name, config in self.RISK_CATEGORIES.items():
            example_text = f"Example text containing {config['name']} phrases."
            
            labels = self.generate_labels(example_text)
            labels["category"] = category_name
            
            sample_data.append(labels)
        
        # Add some synthetic variations for each category
        variations_per_category = 3
        for _ in range(variations_per_category):
            import random
            category = random.choice(list(self.RISK_CATEGORIES.keys()))
            config = self.RISK_CATEGORIES[category]
            
            # Generate varied example text based on patterns
            for pattern in config["patterns"][:2]:  # Use first 2 patterns
                example_text = f"Sample {category} content: " + str(pattern)[:100]
                labels = self.generate_labels(example_text)
                labels["category"] = category
                
                sample_data.append(labels)
        
        # Save samples
        if sample_data:
            import pandas as pd
            sample_df = pd.DataFrame(sample_data)
            sample_df.to_json(
                self.output_dir / "sample_dataset.json", 
                orient="records",
                indent=2
            )
            
            return [str(self.output_dir / "sample_dataset.json")]
        
        return []


def main():
    """Main entry point for dataset creation."""
    
    # Configuration
    INPUT_DIR = r"./dataset/input"  # Directory with PDF files
    OUTPUT_FORMAT = "json"  # Options: json, parquet, csv
    
    print("=" * 60)
    print("ToS Security Risk Detection Dataset Creator")
    print("=" * 60)
    print(f"\nRisk Categories:")
    
    for category_name, config in ToSAnnotationPipeline.RISK_CATEGORIES.items():
        print(f"  • {category_name}: {config['name']} (severity: {config['severity']})")
    
    # Check if input directory exists
    if not Path(INPUT_DIR).exists():
        print(f"\n⚠️ Input directory '{INPUT_DIR}' does not exist.")
        print("Creating it for you...")
        Path(INPUT_DIR).mkdir(parents=True, exist_ok=True)
        print("Create your PDF files in this directory and run again.")
    else:
        # Initialize pipeline
        pipeline = ToSAnnotationPipeline(output_dir="./dataset/labeled")
        
        # Create sample dataset for testing/ML training
        print("\nCreating sample labeled dataset...")
        samples = pipeline.create_sample_for_testing(num_samples=5)
        
        if samples:
            print(f"\nSample datasets created:")
            for sample_path in samples:
                file_size = os.path.getsize(sample_path) / 1024
                print(f"  • {os.path.basename(sample_path)} ({file_size:.2f} KB)")
        
        # Process actual data if available
        print("\nWould you like to process PDF files?")
        print("Place your ToS PDF files in './dataset/input/' and run again.")
    
    print("\n" + "=" * 60)
    print("Next steps:")
    print("1. Collect/label more ToS documents")
    print("2. Run fine-tuning script once dataset is ready")
    print("3. Test model with sample_dataset.json")
    print("=" * 60)


if __name__ == "__main__":
    main()

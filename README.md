# Security Risk Detection System for ToS Documents

This system detects security risks in Terms-of-Service (ToS) documents based on 5 critical risk categories:

1. **Data Collection for AI-Model Training** - Detects clauses where company collects user data for training ML/AI models
2. **Lack of User Ownership** - Identifies terms where users don't own their content/data  
3. **Malicious Protection of Company's Self-Interest** - Finds self-serving clauses (liability waivers, indemnification)
4. **Warranty Voiding Due to User Self-Service** - Detects warranty voiding through user actions
5. **Severe Restrictions Due to Tiered Subscription Model** - Identifies restrictive subscription terms

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Place ToS PDF files in the input directory:

```bash
mkdir -p dataset/input
# Copy your ToS PDFs to ./dataset/input/
```

Create labeled dataset (if you have ground truth labels):

```bash
python dataset/create_labeled_dataset.py
```

### 3. Train Model (First Time Only)

```bash
cd scripts
python train_model.py --dataset ../dataset/labeled/sample_dataset.json
# Or use default dataset path
python train_model.py
```

Model will be saved to `./fine_tuned_model/`

### 4. Run Inference

Analyze a single PDF:

```bash
python inference.py --pdf ./tos_document.pdf
```

Or process multiple PDFs:

```bash
python inference.py --batch ./dataset/input/
```

---

## 📁 Project Structure

```
kenshi-1.0/
├── pdf_parsing.py                 # Core PDF parsing logic (fixed)
├── requirements.txt               # Dependencies
├── dataset/
│   ├── create_labeled_dataset.py  # Dataset labeling pipeline
│   └── labeled/                   # Output directory for labeled data
├── scripts/
│   ├── fine_tune_security_model.py    # Model setup & configuration
│   ├── train_model.py                 # Training script
│   └── inference.py                   # Inference/analysis script
└── README.md                      # This file
```

---

## 🔬 How It Works

### Architecture Overview

```
[ToS PDF] → [Text Extraction] → [Paragraph Segmentation] 
    ↓
[Risk Classification] → [Aggregation] → [Risk Report]
    ↓
[Security Recommendations]
```

### Training Pipeline

1. **Dataset**: Labeled ToS documents with 5 risk categories
2. **Model**: BERT-based transformer (fine-tuned for 5-class classification)
3. **Output**: Risk scores and detected category names per document

---

## 📊 Risk Categories in Detail

| Category | What It Detects | Why It Matters |
|----------|-----------------|----------------|
| Data Collection | "We train AI models on your data" | Privacy violation risk |
| Lack of Ownership | "You don't own your content" | User rights concern |
| Malicious Protection | "Indemnify us", "Limit liability" | Self-serving terms |
| Warranty Voiding | "Self-service voids warranty" | Consumer protection issue |
| Tiered Restrictions | "Upgrade needed for access" | Business model restriction |

---

## 🧪 Testing the System

### Test with sample PDF (if available)

```bash
python inference.py --pdf ./test_document.pdf
```

Expected output:

```json
{
  "pdf_path": "./test_document.pdf",
  "overall_risk_score": 0.45,
  "high_risk_fragments": 12,
  "dominant_risks": [
    {
      "category": "malicious_protection",
      "confidence": 0.78
    }
  ],
  "recommendation": "Moderate risk - Review specific clauses identified"
}
```

---

## 🔧 Configuration Options

### Training

```bash
python train_model.py \
    --dataset ./dataset/labeled/sample_dataset.json \
    --epochs 5 \
    --batch-size 4
```

### Inference

```bash
python inference.py \
    --model ./fine_tuned_model_custom \
    --output results.json
```

---

## 🎯 Next Steps

1. **Collect more ToS documents** → Improve model training data
2. **Fine-tune on domain-specific data** → Better accuracy for your use case
3. **Deploy as API service** → Use FastAPI or similar framework
4. **Add visualization** → Create risk dashboard reports

---

## 📖 Related Resources

- [Kaggle ToS Corpus](https://www.kaggle.com/datasets/sonu1607/tosdr-terms-of-service-corpus)
- [Transformers Documentation](https://huggingface.co/docs/transformers/)

---

## ⚠️ Disclaimer

This system is a proof-of-concept for educational purposes. Risk assessment should be reviewed by legal professionals before making decisions based on automated analysis.

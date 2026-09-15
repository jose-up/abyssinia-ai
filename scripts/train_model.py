#!/usr/bin/env python3
"""
Security Risk Detection Model Training Script

This script fine-tunes a pre-trained BERT model to detect the 5 security risk categories:
1. Data collection for AI-model training
2. Lack of user ownership
3. Malicious protection of company's self-interest
4. Warranty voiding due to user self-service
5. Severe restrictions due to tiered subscription model
"""

import json
import os
from typing import List, Dict
from pathlib import Path


def load_dataset(dataset_path: str) -> List[Dict]:
    """Load and prepare training dataset."""

    # Read JSON file
    with open(dataset_path, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} examples from {dataset_path}")
    return data


def convert_to_transformers_format(raw_data: List[Dict]) -> Dict:
    """Convert raw dataset to HuggingFace format."""

    # Import transformers for proper conversion
    try:
        from datasets import Dataset, DatasetDict

        # Create dataset
        dataset = Dataset.from_list(raw_data)

        return {
            "train": dataset,
            "dataset_file": dataset_path
        }

    except ImportError:
        print("Installing transformers library...")
        os.system("pip install datasets")
        from datasets import Dataset

        dataset = Dataset.from_list(raw_data)
        return {"train": dataset}


def setup_model(
    model_name: str = "bert-base-uncased",
    num_labels: int = 5,
    output_dir: str = "./fine_tuned_model"
) -> Dict:
    """Setup training model with appropriate configuration."""

    print(f"\nUsing pre-trained model: {model_name}")
    print(f"Number of risk categories: {num_labels}")

    # Create fine-tuned model
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model  # Optional: for parameter-efficient fine-tuning

    # Load base model
    print("Loading pre-trained BERT model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Create classification head
    print(f"Adding classification head for {num_labels} categories...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={i: f"{i}"},  # Temporary - will be updated after training
        label2id={f"{i}": i for i in range(num_labels)}
    )

    # Freeze base model (fine-tune only classification head)
    for param in model.parameters():
        param.requires_grad = True

    print("✓ Model configuration complete")

    return {
        "model": model,
        "tokenizer": tokenizer,
        "num_labels": num_labels
    }


def create_training_args(
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    save_dir: str = "./fine_tuned_model"
) -> Dict:
    """Create training arguments."""

    from transformers import TrainingArguments

    # Create output directory if needed
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    return TrainingArguments(
        output_dir=save_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_steps=0,  # Save at epoch end
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_dir="./logs",
        logging_steps=50,
        report_to="none",  # Disable Weights & Biases tracking
        fp16=False,  # Enable if you have GPU with CUDA support
    )


def train_model(
    model_config: Dict,
    training_data: Dict,
    training_args: TrainingArguments
) -> None:
    """Execute model training."""

    from transformers import Trainer, DataCollatorWithPadding

    # Prepare collator for padding variable-length sequences
    collator = DataCollatorWithPadding(tokenizer=model_config["tokenizer"])

    # Create trainer
    trainer = Trainer(
        model=model_config["model"],
        train_dataset=training_data["train"],
        args=training_args,
        data_collator=collator
    )

    print("\nStarting training...")
    print("This may take several minutes depending on dataset size.")

    # Train the model
    trainer.train()

    # Save trained model
    print("\nSaving fine-tuned model...")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

    # Update label mappings in saved config
    with open(os.path.join(training_args.output_dir, "model_config.json"), 'w') as f:
        json.dump({
            "risk_categories": [
                "data_collection",
                "lack_of_ownership",
                "malicious_protection",
                "warranty_voiding",
                "tiered_restrictions"
            ],
            "category_names": {
                "data_collection": "Data Collection for AI Training",
                "lack_of_ownership": "Lack of User Ownership",
                "malicious_protection": "Malicious Self-Interest Protection",
                "warranty_voiding": "Warranty Voiding Due to Self-Service",
                "tiered_restrictions": "Severe Tiered Subscription Restrictions"
            }
        }, f, indent=2)

    print("✓ Training complete! Model saved to:", training_args.output_dir)


def run_full_training_pipeline(
    dataset_path: str = "./dataset/labeled/sample_dataset.json",
    model_name: str = "bert-base-uncased",
    output_dir: str = "./fine_tuned_model",
    epochs: int = 3,
    batch_size: int = 4
):
    """Run complete training pipeline."""

    print("=" * 70)
    print("Security Risk Detection Model Training")
    print("=" * 70)

    # Step 1: Load dataset
    raw_data = load_dataset(dataset_path)

    # Convert to HuggingFace format
    print("\nPreparing dataset for training...")
    training_data = convert_to_transformers_format(raw_data)

    # Create model configuration
    print("\nSetting up model architecture...")
    model_config = setup_model(
        model_name=model_name,
        num_labels=5,  # Our 5 risk categories
        output_dir=output_dir
    )

    # Create training arguments
    from transformers import TrainingArguments
    training_args = create_training_args(
        epochs=epochs,
        batch_size=batch_size,
        save_dir=output_dir
    )

    # Step 2: Train model
    train_model(
        model_config=model_config,
        training_data=training_data,
        training_args=training_args
    )


def main():
    """Main entry point for training."""

    import argparse

    parser = argparse.ArgumentParser(description="Train Security Risk Detection Model")
    parser.add_argument("--dataset", type=str, default="./dataset/labeled/sample_dataset.json",
                        help="Path to labeled dataset")
    parser.add_argument("--model", type=str, default="bert-base-uncased",
                        help="Pre-trained model name")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Training batch size")

    args = parser.parse_args()

    try:
        run_full_training_pipeline(
            dataset_path=args.dataset,
            model_name=args.model,
            output_dir=f"./fine_tuned_model_{args.epochs}e",  # Save with epoch count
            epochs=args.epochs,
            batch_size=args.batch_size
        )
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nTo fix this:")
        print("1. Create labeled data: python dataset/create_labeled_dataset.py")
        print("2. Place PDF files in: ./dataset/input/")
        print("3. Re-run training after dataset is created")


if __name__ == "__main__":
    main()

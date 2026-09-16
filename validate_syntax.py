#!/usr/bin/env python3
"""Quick syntax validation script for the created files."""

import ast
import sys


def validate_file(filepath):
    """Validate Python syntax of a file."""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()
        ast.parse(source)
        print(f"✓ {filepath} - Syntax OK")
        return True
    except SyntaxError as e:
        print(f"✗ {filepath} - Syntax Error: {e}")
        return False


def main():
    """Main validation."""
    files_to_validate = [
        "scripts/train_model.py",
        "scripts/inference.py", 
        "dataset/create_labeled_dataset.py",
        "pdf_parsing.py"
    ]
    
    all_ok = True
    for file_path in files_to_validate:
        if not validate_file(file_path):
            all_ok = False
    
    print("\n" + "=" * 50)
    if all_ok:
        print("All files have valid Python syntax!")
    else:
        print("Some files have syntax errors.")
    
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

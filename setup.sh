#!/bin/bash

# Setup script for RAG System v1

echo "=========================================="
echo "RAG System v1 - Setup Script"
echo "=========================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Install Ollama from https://ollama.ai"
echo "2. Download Mistral NeMo model: ollama pull mistral-nemo"
echo "3. Activate the environment: source venv/bin/activate"
echo "4. Download dataset: python src/data/download_dataset.py"
echo "5. Build index: python src/indexing/build_index.py"
echo "6. Run the system: python src/main.py"
echo ""

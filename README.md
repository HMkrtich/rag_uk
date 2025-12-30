# RAG System v1 - Movie Recommendation System

A Retrieval-Augmented Generation (RAG) system using local LLM for movie recommendations and information retrieval.

## Features

- Local LLM integration using Ollama
- Vector database for efficient similarity search
- Movie dataset processing and indexing
- Interactive query interface

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Install Ollama and download Mistral NeMo model:
```bash
# Install Ollama from https://ollama.ai
ollama pull mistral-nemo  # Mistral NeMo 12B Instruct
```

3. Download and prepare the dataset:
```bash
python src/data/download_dataset.py
```

4. Index the documents:
```bash
python src/indexing/build_index.py
```

5. Run the RAG system:
```bash
python src/main.py
```

## Project Structure

```
RAG_v1/
├── src/
│   ├── data/              # Data loading and preprocessing
│   ├── embeddings/        # Embedding generation
│   ├── indexing/          # Vector database and indexing
│   ├── retrieval/         # Document retrieval logic
│   ├── generation/        # LLM generation
│   └── utils/             # Utility functions
├── data/                  # Dataset storage
├── config/                # Configuration files
├── tests/                 # Unit tests
└── notebooks/             # Jupyter notebooks for experimentation
```

## Configuration

Edit `config/config.yaml` to customize:
- LLM model selection
- Embedding model
- Number of retrieved documents
- Other parameters

# RAG System Setup Guide - Mistral NeMo 12B Instruct

## Overview
This RAG (Retrieval-Augmented Generation) system uses **Mistral NeMo 12B Instruct** as the local LLM for movie recommendations and information retrieval.

## Prerequisites
- Python 3.8 or higher
- 16GB+ RAM recommended for running Mistral NeMo 12B
- Ollama installed

## Quick Start

### 1. Install Ollama
```bash
# macOS
brew install ollama

# Or download from https://ollama.ai
```

### 2. Pull Mistral NeMo Model
```bash
ollama pull mistral-nemo
```

This will download the **Mistral NeMo 12B Instruct** model (~7GB).

### 3. Run Setup Script
```bash
chmod +x setup.sh
./setup.sh
```

### 4. Activate Virtual Environment
```bash
source venv/bin/activate
```

### 5. Download Movie Dataset
```bash
python src/data/download_dataset.py
```

This downloads the TMDB 5000 Movies dataset from Kaggle.

### 6. Build Vector Index
```bash
python src/indexing/build_index.py
```

This creates embeddings and builds the ChromaDB vector database.

### 7. Run the RAG System
```bash
python src/main.py
```

## Example Queries

Try asking questions like:
- "What are some good sci-fi movies?"
- "Tell me about movies directed by Christopher Nolan"
- "Recommend movies similar to Inception"
- "What is the plot of The Dark Knight?"

## Architecture

```
Query → Embeddings → Vector Search (ChromaDB) → Top-K Documents
                                                        ↓
                                                  Context + Query
                                                        ↓
                                            Mistral NeMo 12B Instruct
                                                        ↓
                                                   Response
```

## Model Information

**Mistral NeMo 12B Instruct**
- Parameters: 12 billion
- Context Window: 4096 tokens
- Optimized for: Instruction following and conversational AI
- Quantization: Ollama uses optimized quantization for efficient inference

## Configuration

Edit `config/config.yaml` to adjust:
- `llm.temperature`: Control randomness (0.0-1.0)
- `llm.max_tokens`: Maximum response length
- `retrieval.top_k`: Number of documents to retrieve
- `embeddings.model`: Change embedding model

## Troubleshooting

### Ollama Connection Issues
```bash
# Check if Ollama is running
ollama list

# Start Ollama service
ollama serve
```

### Memory Issues
If you encounter OOM errors, try:
1. Reducing `llm.max_tokens` in config
2. Using a smaller model: `ollama pull mistral:7b`
3. Reducing `retrieval.top_k` to retrieve fewer documents

### Dataset Issues
If the dataset download fails:
1. Manually download from: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
2. Place `tmdb_5000_movies.csv` in `data/` folder

## Project Structure Details

- **src/data/**: Dataset loading and preprocessing
- **src/embeddings/**: Sentence embeddings generation
- **src/indexing/**: Vector database management
- **src/retrieval/**: Document retrieval logic
- **src/generation/**: LLM integration (Mistral NeMo)
- **src/rag_pipeline.py**: Main RAG orchestration
- **config/config.yaml**: All configuration settings

## Testing

Run tests:
```bash
pytest tests/
```

## Next Steps

1. Experiment with different prompts
2. Adjust retrieval parameters for better results
3. Try different embedding models
4. Add custom movie datasets
5. Implement conversation history

## Resources

- [Ollama Documentation](https://github.com/ollama/ollama)
- [Mistral AI](https://mistral.ai/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)

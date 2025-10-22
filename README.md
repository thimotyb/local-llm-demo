# Local LLM Demo with Ollama

A comprehensive demonstration of using local Large Language Models (LLMs) with Ollama and Python. This demo covers basic usage, document grounding with RAG (Retrieval Augmented Generation), and model customization techniques.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Demo Scripts](#demo-scripts)
- [Usage Examples](#usage-examples)
- [Key Concepts](#key-concepts)
- [Troubleshooting](#troubleshooting)
- [Additional Resources](#additional-resources)

## Overview

This project demonstrates three main aspects of working with local LLMs:

1. **Basic Ollama Usage**: Text generation, streaming, chat conversations, and parameter tuning
2. **RAG with Embeddings**: Grounding LLM responses with local documents using vector embeddings
3. **Model Customization**: Creating specialized models with custom system prompts and parameters

## Prerequisites

### System Requirements

- **RAM**: Minimum 8GB (16GB+ recommended)
- **Storage**: 10GB+ free space for models
- **OS**: Linux, macOS, or Windows (WSL2)
- **Python**: 3.8 or higher

### Hardware Considerations

Model size determines RAM requirements:
- Small models (1-3B parameters): 8GB RAM
- Medium models (7-8B parameters): 16GB RAM
- Large models (13B+ parameters): 32GB+ RAM

## Installation

### Step 1: Install Ollama

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS:**
```bash
brew install ollama
```

**Windows:**
Download from [ollama.com](https://ollama.com) and run the installer.

### Step 2: Start Ollama Service

```bash
# On Linux/macOS (if not auto-started)
ollama serve

# Verify it's running
curl http://localhost:11434
```

### Step 3: Pull Required Models

```bash
# Main language model (choose one based on your RAM)
ollama pull llama3.2        # 3B model, ~2GB
# OR
ollama pull llama3.1:8b     # 8B model, ~4.7GB

# Embedding model (required for RAG demo)
ollama pull nomic-embed-text
```

### Step 4: Install Python Dependencies

```bash
# Clone or navigate to the project directory
cd local-llm-demo

# Install required packages
pip install -r requirements.txt
```

## Project Structure

```
local-llm-demo/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── 01_basic_ollama_demo.py       # Basic usage examples
├── 02_rag_with_embeddings.py     # RAG/document grounding
├── 03_model_customization.py     # Model specialization
└── sample_docs/                   # Sample documents for RAG
    ├── ollama_intro.txt
    ├── rag_explained.md
    ├── python_ollama.txt
    └── model_comparison.txt
```

## Demo Scripts

### 1. Basic Ollama Demo (`01_basic_ollama_demo.py`)

Demonstrates fundamental Ollama operations:
- Listing available models
- Simple text generation
- Streaming responses
- Chat conversations with history
- Parameter tuning (temperature, top_p)

**Run the demo:**
```bash
python 01_basic_ollama_demo.py
```

**Key Features:**
- Non-streaming vs streaming generation
- Chat format with conversation memory
- Adjusting creativity with temperature
- Performance metrics

### 2. RAG with Embeddings (`02_rag_with_embeddings.py`)

Shows how to ground LLM responses with local documents:
- Document loading and chunking
- Creating embeddings with Ollama
- Vector storage with ChromaDB
- Semantic search and retrieval
- Context-aware generation

**Run the demo:**
```bash
# Guided demo with predefined queries
python 02_rag_with_embeddings.py

# Interactive mode - ask your own questions
python 02_rag_with_embeddings.py interactive
```

**What it does:**
1. Loads documents from `sample_docs/`
2. Splits them into chunks
3. Creates embeddings for each chunk
4. Stores embeddings in a vector database
5. Retrieves relevant chunks for queries
6. Generates answers grounded in documents

### 3. Model Customization (`03_model_customization.py`)

Demonstrates model specialization techniques:
- Creating custom models with Modelfiles
- Setting system prompts
- Parameter customization
- Few-shot learning examples
- JSON output mode

**Run the demo:**
```bash
# Run all customization demos
python 03_model_customization.py

# List custom models created
python 03_model_customization.py list

# Clean up custom models
python 03_model_customization.py cleanup
```

**Created Models:**
- `python-helper`: Python programming assistant
- `ml-tutor`: Machine learning tutor
- `doc-writer`: Code documentation generator
- `large-context`: Extended context window
- `json-extractor`: Structured JSON output

## Usage Examples

### Basic Text Generation

```python
import ollama

response = ollama.generate(
    model='llama3.2',
    prompt='Explain quantum computing in simple terms.'
)
print(response['response'])
```

### Streaming for Real-Time Output

```python
import ollama

stream = ollama.generate(
    model='llama3.2',
    prompt='Write a story about AI',
    stream=True
)

for chunk in stream:
    print(chunk['response'], end='', flush=True)
```

### Chat with History

```python
import ollama

messages = [
    {'role': 'user', 'content': 'What is Python?'}
]

response = ollama.chat(model='llama3.2', messages=messages)
print(response['message']['content'])

# Continue conversation
messages.append(response['message'])
messages.append({'role': 'user', 'content': 'What are its main uses?'})

response = ollama.chat(model='llama3.2', messages=messages)
print(response['message']['content'])
```

### Creating Embeddings

```python
import ollama

embedding = ollama.embeddings(
    model='nomic-embed-text',
    prompt='Your text here'
)
print(f"Embedding dimension: {len(embedding['embedding'])}")
```

### Custom Model Creation

```python
import ollama

modelfile = """
FROM llama3.2
PARAMETER temperature 0.7
SYSTEM You are a helpful coding assistant specializing in Python.
"""

ollama.create(model='my-assistant', modelfile=modelfile)
```

## Key Concepts

### RAG (Retrieval Augmented Generation)

RAG enhances LLM responses by retrieving relevant information from a knowledge base:

**Benefits:**
- Reduces hallucinations with factual grounding
- Keeps information current without retraining
- Provides source attribution
- Enables domain-specific knowledge

**Process:**
1. Index documents as embeddings
2. Convert query to embedding
3. Find similar document chunks
4. Include relevant chunks in prompt
5. Generate grounded response

### Embeddings

Embeddings are vector representations of text that capture semantic meaning:
- Similar concepts have similar vectors
- Enable semantic search (meaning-based, not keyword-based)
- Typically 768-1536 dimensions
- Created by specialized models (e.g., nomic-embed-text)

### Vector Databases

Store and efficiently search embeddings:
- **ChromaDB**: Easy to use, good for prototyping
- **Pinecone**: Managed, scalable solution
- **Weaviate**: Open source with GraphQL API
- **Qdrant**: High performance, Rust-based

### Model Customization

**Modelfiles** define custom model behavior:
- Base model selection
- System prompts
- Generation parameters
- Few-shot examples

**When to customize:**
- Consistent personality/tone needed
- Domain-specific responses
- Structured output requirements
- Parameter optimization for use case

### Fine-Tuning vs RAG

**RAG (Retrieval Augmented Generation):**
- Adds factual knowledge
- Easy to update
- No GPU training required
- Best for: Q&A, documentation, current info

**Fine-Tuning:**
- Changes behavior/style
- Requires training data and GPU
- Permanent model modification
- Best for: Specialized tasks, tone/style

**Combination:**
Many applications benefit from both - fine-tune for behavior, RAG for knowledge.

## Troubleshooting

### Ollama Not Running

**Error:** `Connection refused` or `Ollama not found`

**Solution:**
```bash
# Check if Ollama is running
curl http://localhost:11434

# Start Ollama
ollama serve
```

### Model Not Found

**Error:** `model 'llama3.2' not found`

**Solution:**
```bash
# Pull the model
ollama pull llama3.2

# List available models
ollama list
```

### Out of Memory

**Error:** System freezes or crashes

**Solutions:**
1. Use a smaller model:
   ```bash
   ollama pull llama3.2:1b  # Smallest option
   ```
2. Close other applications
3. Increase swap space (Linux)
4. Use quantized models (Q4, Q5 variants)

### Slow Performance

**Issues:**
- Slow response generation
- High CPU usage

**Solutions:**
1. Ensure model is kept in memory:
   ```python
   ollama.generate(model='llama3.2', prompt='test', keep_alive='10m')
   ```
2. Use GPU if available (Ollama auto-detects)
3. Choose smaller model
4. Reduce context window size

### ChromaDB Import Error

**Error:** `ModuleNotFoundError: No module named 'chromadb'`

**Solution:**
```bash
pip install chromadb
```

### Embedding Model Issues

**Error:** Issues with `nomic-embed-text`

**Solution:**
```bash
# Pull embedding model
ollama pull nomic-embed-text

# Verify it's available
ollama list | grep nomic
```

## Additional Resources

### Ollama Documentation
- Official Docs: https://ollama.com/docs
- Model Library: https://ollama.com/library
- GitHub: https://github.com/ollama/ollama

### Python Library
- PyPI: https://pypi.org/project/ollama/
- GitHub: https://github.com/ollama/ollama-python

### Related Tools
- **ChromaDB**: https://www.trychroma.com/
- **LangChain**: https://python.langchain.com/ (Advanced RAG)
- **LlamaIndex**: https://www.llamaindex.ai/ (Document indexing)

### Model Information
- **Llama**: https://ai.meta.com/llama/
- **Mistral**: https://mistral.ai/
- **Model Cards**: Check ollama.com/library for details

### Learning Resources
- RAG Tutorial: https://www.pinecone.io/learn/retrieval-augmented-generation/
- Embeddings Guide: https://www.deeplearning.ai/resources/natural-language-processing/
- Prompt Engineering: https://platform.openai.com/docs/guides/prompt-engineering

## Best Practices

### Performance
1. Keep frequently used models in memory
2. Use streaming for long responses
3. Batch process when possible
4. Monitor system resources

### RAG Implementation
1. Choose appropriate chunk sizes (200-500 words)
2. Use overlap between chunks (10-20%)
3. Retrieve 3-5 relevant chunks
4. Filter by similarity threshold
5. Update knowledge base regularly

### Model Selection
1. Start small, scale up as needed
2. Match model to task (CodeLlama for code, etc.)
3. Consider context window for long documents
4. Test multiple models for your use case

### Security & Privacy
1. Never include sensitive data in system prompts
2. Sanitize user inputs
3. Implement rate limiting
4. Monitor for prompt injection attempts
5. Keep Ollama updated

## Next Steps

After completing these demos:

1. **Build Your Application**: Use these examples as a foundation
2. **Explore Other Models**: Try different models from Ollama library
3. **Advanced RAG**: Integrate LangChain or LlamaIndex
4. **Fine-Tuning**: Learn to fine-tune models for specific tasks
5. **Production Deployment**: Consider API wrappers, caching, monitoring

## Contributing

This is an educational demo. Feel free to:
- Add more examples
- Improve documentation
- Share your use cases
- Report issues

## License

This demo is provided as-is for educational purposes.

---

**Happy Learning!** If you found this helpful, consider exploring the official Ollama documentation and experimenting with different models and techniques.

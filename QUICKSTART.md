# Quick Start Guide

Get up and running with the Ollama demos in minutes!

## 1. Install Ollama

Choose your platform:

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS:**
```bash
brew install ollama
```

**Windows:**
Download and run the installer from [ollama.com](https://ollama.com)

## 2. Start Ollama

```bash
ollama serve
```

Leave this terminal running and open a new one for the next steps.

## 3. Pull Models

```bash
# Main language model (choose based on RAM)
ollama pull llama3.2        # 2GB - for 8GB+ RAM
# OR
ollama pull llama3.1:8b     # 4.7GB - for 16GB+ RAM

# Embedding model (needed for RAG demo)
ollama pull nomic-embed-text
```

## 4. Install Python Dependencies

```bash
cd local-llm-demo
pip install -r requirements.txt
```

## 5. Verify Setup

```bash
python setup_check.py
```

If all checks pass, you're ready!

## 6. Run the Demos

### Demo 1: Basic Usage
```bash
python 01_basic_ollama_demo.py
```

Learn about:
- Text generation
- Streaming responses
- Chat conversations
- Parameter tuning

### Demo 2: Document Grounding (RAG)
```bash
python 02_rag_with_embeddings.py
```

See how to:
- Load and process documents
- Create embeddings
- Search for relevant context
- Generate grounded responses

Try interactive mode:
```bash
python 02_rag_with_embeddings.py interactive
```

### Demo 3: Model Customization
```bash
python 03_model_customization.py
```

Learn to:
- Create custom models
- Set system prompts
- Use few-shot learning
- Generate structured output

## Quick Tips

- **First run is slower**: Models load into memory
- **Use streaming**: Better UX for long responses
- **Start small**: Use smaller models, then scale up
- **Check RAM**: Monitor usage with `htop` or Activity Monitor
- **Keep models loaded**: Set `keep_alive` parameter

## Troubleshooting

**Ollama not running?**
```bash
curl http://localhost:11434  # Should return "Ollama is running"
```

**Model not found?**
```bash
ollama list  # Check available models
ollama pull llama3.2  # Pull if missing
```

**Out of memory?**
```bash
ollama pull llama3.2:1b  # Try smallest model (1.3GB)
```

## Next Steps

1. Read the full [README.md](README.md) for detailed explanations
2. Modify the scripts for your use case
3. Try different models from [ollama.com/library](https://ollama.com/library)
4. Experiment with your own documents in `sample_docs/`

## Example Use Cases

After the demos, try building:
- Personal knowledge assistant with your documents
- Code documentation generator
- Customer support chatbot
- Content summarizer
- Question answering system

---

Need help? Check the [README.md](README.md) for detailed troubleshooting and resources.

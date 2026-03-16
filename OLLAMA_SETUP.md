# Ollama Setup Guide for Granite Vision Pipeline

This guide explains how to use your local Ollama instance for vision processing instead of Hugging Face transformers.

## 🚀 **Quick Start with Ollama**

### 1. **Install and Setup Ollama**

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.ai/install.sh | sh

# Or download from https://ollama.ai/download

# Start Ollama server
ollama serve
```

### 2. **Pull Vision Model**

```bash
# Pull LLaVA model (recommended for vision tasks)
ollama pull llava:latest

# Alternative vision models
ollama pull llava:13b        # Larger, more capable
ollama pull llava:7b         # Smaller, faster
ollama pull moondream:latest # Lightweight vision model
ollama pull bakllava:latest  # Another vision option
```

### 3. **Install Pipeline Dependencies**

```bash
# Install the updated requirements including Ollama support
pip install -r requirements.txt
```

### 4. **Use Ollama in the Pipeline**

```bash
# Process document with Ollama backend
python main.py process document.pdf --vision-backend ollama

# Process with custom Ollama configuration
python main.py process document.pdf \
  --vision-backend ollama \
  --ollama-host http://localhost:11434 \
  --ollama-model granite-vision:latest
```

## ⚙️ **Configuration Options**

### Environment Variables

Set these environment variables to configure Ollama as default:

```bash
export GRANITE_VISION_BACKEND=ollama
export OLLAMA_HOST=http://localhost:11434
export OLLAMA_MODEL=llava:latest
export OLLAMA_TIMEOUT=120
```

### Python Configuration

```python
from src.config import ModelConfig

# Configure for Ollama
model_config = ModelConfig(
    vision_backend="ollama",
    ollama_host="http://localhost:11434",
    ollama_model="granite-vision:latest",
    ollama_timeout=120
)
```

### Notebook Configuration

```python
# In Jupyter notebook
model_config = ModelConfig(
    vision_backend="ollama",
    ollama_host="http://localhost:11434",
    ollama_model="granite-vision:latest"
)

pipeline = DocumentAnalysisPipeline(config, model_config)
```

## 🔧 **Advanced Configuration**

### Custom Ollama Host

If running Ollama on a different machine:

```bash
python main.py process document.pdf \
  --vision-backend ollama \
  --ollama-host http://192.168.1.100:11434 \
  --ollama-model granite-vision:latest
```

### Different Model Versions

```bash
# Use specific model version
python main.py process document.pdf \
  --vision-backend ollama \
  --ollama-model granite-vision:3.2-2b

# Use custom fine-tuned model
python main.py process document.pdf \
  --vision-backend ollama \
  --ollama-model my-custom-granite:latest
```

## 📊 **Comparison: Ollama vs Hugging Face**

| Feature | Ollama | Hugging Face |
|---------|--------|--------------|
| **Setup** | Simple local install | Requires PyTorch, CUDA |
| **Memory** | Optimized for local use | Higher memory usage |
| **Performance** | Good for local inference | Better with GPU |
| **Customization** | Easy model swapping | More configuration options |
| **Dependencies** | Minimal Python deps | Heavy ML dependencies |
| **Offline** | ✅ Fully offline | ❌ Requires internet for download |

## 🛠️ **Troubleshooting**

### Connection Issues

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Check available models
ollama list

# Test model
ollama run granite-vision:latest "Describe this image"
```

### Model Issues

```bash
# Pull model again
ollama pull granite-vision:latest

# Check model status
ollama show granite-vision:latest
```

### Performance Optimization

```bash
# Set memory limits
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1

# Use GPU if available
export OLLAMA_GPU_LAYERS=35
```

## 📈 **Benefits of Using Ollama**

### 1. **Local Processing**
- No internet dependency after setup
- Full data privacy and security
- Consistent performance

### 2. **Resource Efficiency**
- Lower memory footprint
- Better CPU utilization
- No need for large GPU memory

### 3. **Easy Model Management**
- Simple model switching: `ollama run model-name`
- Version control: `ollama pull model:version`
- Multiple models: Easy to test different versions

### 4. **Integration Flexibility**
- REST API interface
- Language agnostic
- Easy to scale and deploy

## 🔄 **Switching Between Backends**

The pipeline supports both backends simultaneously:

```bash
# Use Hugging Face (default)
python main.py process doc.pdf --vision-backend huggingface

# Use Ollama
python main.py process doc.pdf --vision-backend ollama

# Compare results
python main.py batch input_dir/ --vision-backend huggingface -o results_hf/
python main.py batch input_dir/ --vision-backend ollama -o results_ollama/
```

## 📝 **Example Usage Patterns**

### Local Development
```bash
# Quick local processing
python main.py process report.pdf --vision-backend ollama --mode fast
```

### Batch Processing
```bash
# Process multiple documents locally
python main.py batch documents/ --vision-backend ollama --output results/
```

### Production Deployment
```bash
# Use remote Ollama instance
python main.py process doc.pdf \
  --vision-backend ollama \
  --ollama-host http://ollama-server:11434 \
  --ollama-model granite-vision:production
```

This setup gives you the flexibility to use either local Ollama or Hugging Face transformers based on your needs, infrastructure, and performance requirements.
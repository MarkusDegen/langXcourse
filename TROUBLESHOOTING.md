# Troubleshooting Guide

Common issues and solutions for the Agentic AI Training Course.

## Installation Issues

### Ollama Not Found

**Problem**: `ollama: command not found`

**Solution**:
```bash
# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows
# Download from https://ollama.com/download

# Verify installation
ollama --version
```

### Model Not Available

**Problem**: `Error: model not found`

**Solution**:
```bash
# Pull required models
ollama pull llama3.2
ollama pull nomic-embed-text

# Verify models
ollama list
```

### Python Package Conflicts

**Problem**: Version conflicts or import errors

**Solution**:
```bash
# Create fresh virtual environment
python -m venv venv_fresh
source venv_fresh/bin/activate  # Linux/Mac
# OR
venv_fresh\Scripts\activate  # Windows

# Reinstall
pip install --upgrade pip
pip install -r requirements.txt
```

## Runtime Issues

### Ollama Connection Error

**Problem**: `Failed to connect to Ollama`

**Solution**:
```bash
# Check if Ollama is running
ps aux | grep ollama  # Linux/Mac
# OR
tasklist | findstr ollama  # Windows

# Start Ollama service
ollama serve

# In another terminal, test
ollama run llama3.2
```

### Slow Performance

**Problem**: Examples run very slowly

**Causes & Solutions**:

1. **First-time model loading**: Normal, wait for download
2. **Limited RAM**: Close other applications, minimum 8GB recommended
3. **CPU inference**: Expected for local models, consider GPU if available
4. **Large documents**: Use smaller test documents initially

### Out of Memory

**Problem**: `RuntimeError: out of memory`

**Solution**:
```python
# Reduce context size in examples
Settings.context_window = 2048  # Instead of 4096

# Use smaller models
ollama pull llama3.2:1b  # Smaller variant

# Process documents in smaller batches
chunk_size = 256  # Reduce from 512
```

### Import Errors

**Problem**: `ModuleNotFoundError: No module named 'X'`

**Solution**:
```bash
# Ensure virtual environment is activated
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate  # Windows

# Reinstall specific package
pip install package-name

# Or reinstall all
pip install -r requirements.txt
```

## Module-Specific Issues

### Module 2: RAG Fundamentals

**Problem**: "sample_docs not found"

**Solution**:
```bash
# Verify you're in the correct directory
pwd  # Should show .../module_2_rag_fundamentals

# Check if sample_docs exists
ls sample_docs

# If missing, go back to module directory
cd ../module_2_rag_fundamentals
```

**Problem**: Slow indexing

**Solution**:
- Normal for first-time indexing
- Subsequent queries are fast
- Consider reducing document size for testing

### Module 3: Vector Databases

**Problem**: Chroma database permission errors

**Solution**:
```bash
# Remove old database
rm -rf ./chroma_db

# Ensure write permissions
chmod -R u+w .
```

**Problem**: "Collection already exists"

**Solution**:
```python
# Use get_or_create instead of create
collection = client.get_or_create_collection("name")

# Or delete existing
client.delete_collection("name")
```

### Module 4: Agents

**Problem**: Agent loops infinitely

**Solution**:
```python
# Set max_iterations
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=5,  # Limit iterations
    handle_parsing_errors=True
)
```

**Problem**: "Agent stopped due to parsing error"

**Solution**:
- Enable `handle_parsing_errors=True`
- Use `temperature=0` for more deterministic outputs
- Improve tool descriptions
- Some LLMs are better at agent tasks than others

### Module 5: LangGraph

**Problem**: "State key not found"

**Solution**:
```python
# Initialize all state keys
initial_state = {
    "messages": [],  # Don't forget any keys!
    "count": 0,
    "result": ""
}
```

**Problem**: Cycles never terminate

**Solution**:
```python
# Add iteration limit in state
class State(TypedDict):
    iteration: int
    max_iterations: int

# Check in routing function
def should_continue(state):
    if state["iteration"] >= state["max_iterations"]:
        return "end"
    return "continue"
```

### Module 6: Multi-Agent Systems

**Problem**: Agents not coordinating properly

**Solution**:
- Check state is properly passed between agents
- Verify conditional edges are correct
- Add logging to track agent flow
- Test each agent independently first

## Platform-Specific Issues

### Windows

**Problem**: Path issues with backslashes

**Solution**:
```python
import os

# Use os.path.join instead of hardcoded paths
path = os.path.join("module_2_rag_fundamentals", "sample_docs")

# Or use forward slashes (works on Windows too)
path = "module_2_rag_fundamentals/sample_docs"
```

**Problem**: Virtual environment activation fails

**Solution**:
```powershell
# Use PowerShell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Then activate
venv\Scripts\Activate.ps1
```

### Linux

**Problem**: Permission denied errors

**Solution**:
```bash
# Make scripts executable
chmod +x *.py

# Fix directory permissions
chmod -R u+w .
```

### macOS

**Problem**: SSL certificate errors

**Solution**:
```bash
# Install certificates
/Applications/Python\ 3.x/Install\ Certificates.command

# Or use pip
pip install --upgrade certifi
```

## Performance Optimization

### Speed Up Examples

1. **Use smaller models**:
   ```bash
   ollama pull llama3.2:1b
   ```

2. **Reduce chunk size**:
   ```python
   chunk_size = 256  # Smaller chunks
   ```

3. **Limit results**:
   ```python
   similarity_top_k = 2  # Fewer results
   ```

4. **Use lower temperature**:
   ```python
   temperature = 0.1  # More focused
   ```

### Memory Management

```python
# Clear unused indexes
import gc
del index
gc.collect()

# Use smaller embedding models
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
```

## Debugging Tips

### Enable Verbose Mode

```python
# For agents
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True  # See agent reasoning
)

# For LangChain
import langchain
langchain.debug = True
```

### Check Model Status

```bash
# List models
ollama list

# Test model
ollama run llama3.2 "test"

# Check Ollama logs
journalctl -u ollama  # Linux with systemd
```

### Verify Embeddings

```python
# Test embedding generation
from llama_index.embeddings.ollama import OllamaEmbedding

embed = OllamaEmbedding(model_name="nomic-embed-text")
test_embedding = embed.get_text_embedding("test")
print(f"Embedding dimension: {len(test_embedding)}")
```

## Getting Help

If you're still stuck:

1. **Check the example comments**: Each file has detailed comments
2. **Run verify_setup.py**: Diagnoses common issues
3. **Check Ollama status**: `ollama list` and `ollama ps`
4. **Review error messages**: Often indicate exactly what's wrong
5. **Start simple**: Test basic examples before complex ones

## Common Error Messages

### "Connection refused"
- Ollama not running → Run `ollama serve`

### "Model not found"
- Model not pulled → Run `ollama pull model-name`

### "Out of memory"
- Insufficient RAM → Use smaller models or documents

### "Module not found"
- Missing package → Activate venv and reinstall

### "Permission denied"
- File permissions → Run `chmod` or check write access

### "Timeout"
- Slow operation → Increase `request_timeout=240.0`

## Still Having Issues?

1. Check your Python version: `python --version` (need 3.10+)
2. Check your system resources: RAM, disk space
3. Try on a fresh virtual environment
4. Review the specific module's README
5. Test with simpler examples first

## Useful Commands

```bash
# System check
python verify_setup.py

# Test Ollama
ollama list
ollama ps

# Python environment
python --version
pip list

# Clean start
rm -rf venv
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Good luck with your agentic AI development! 🚀

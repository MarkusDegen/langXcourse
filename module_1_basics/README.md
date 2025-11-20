# Module 1: Setup and Basics

## Overview

This module introduces you to working with local LLMs using Ollama and LangChain. You'll learn how to:

- Run a local LLM with Ollama
- Make your first LLM calls
- Use LangChain for prompt management
- Build simple chains
- Add conversation memory

## Prerequisites

Before starting, ensure you have:

1. ✅ Python 3.10+ installed
2. ✅ Ollama installed and running
3. ✅ At least one model pulled (e.g., `llama3.2`)
4. ✅ All requirements installed (`pip install -r ../requirements.txt`)

Run `python ../verify_setup.py` to check your setup.

## Key Concepts

### Local LLMs with Ollama

**Ollama** is a tool that lets you run large language models locally. Benefits:
- No API keys needed
- Complete privacy
- No costs
- Works offline (after initial download)

### LangChain Basics

**LangChain** provides abstractions for working with LLMs:
- **Prompts**: Templates for structuring inputs
- **Chains**: Sequences of operations
- **Memory**: Maintaining conversation context
- **Models**: Uniform interfaces to different LLMs

## Examples

### 01_hello_llm.py
**Goal**: Make your first call to a local LLM

**What you'll learn**:
- Using Ollama directly
- Basic prompt/response patterns
- Understanding model parameters (temperature, etc.)

```bash
python 01_hello_llm.py
```

---

### 02_simple_chain.py
**Goal**: Create a basic LangChain chain

**What you'll learn**:
- LangChain's Ollama integration
- Creating simple chains
- Parsing outputs

```bash
python 02_simple_chain.py
```

---

### 03_prompt_templates.py
**Goal**: Use prompt templates for reusable patterns

**What you'll learn**:
- PromptTemplate usage
- Variable substitution
- Few-shot prompting

```bash
python 03_prompt_templates.py
```

---

### 04_conversation_memory.py
**Goal**: Add memory to maintain conversation context

**What you'll learn**:
- Conversation buffers
- Memory management
- Multi-turn conversations

```bash
python 04_conversation_memory.py
```

---

### 05_output_parsers.py
**Goal**: Structure LLM outputs

**What you'll learn**:
- Parsing structured output
- JSON output parsing
- Pydantic models

```bash
python 05_output_parsers.py
```

## Understanding the Progression

```
Direct Ollama Call
      ↓
LangChain Integration
      ↓
Prompt Templates (reusability)
      ↓
Memory (context)
      ↓
Output Parsing (structure)
```

Each example builds on concepts from the previous one.

## Common Issues

### Ollama not responding
```bash
# Check if Ollama is running
ollama list

# Start Ollama (if needed)
ollama serve
```

### Model not found
```bash
# Pull the required model
ollama pull llama3.2
```

### Import errors
```bash
# Reinstall requirements
pip install -r ../requirements.txt
```

## Next Steps

Once you're comfortable with these basics, proceed to **Module 2: RAG Fundamentals**, where you'll learn to build systems that can answer questions based on your documents.

## Key Takeaways

✅ You can run powerful LLMs completely locally
✅ LangChain provides useful abstractions for common patterns
✅ Prompt templates make your code cleaner and more maintainable
✅ Memory is essential for multi-turn conversations
✅ Output parsers help structure LLM responses for downstream use

---

**Ready for the next module?** → [Module 2: RAG Fundamentals](../module_2_rag_fundamentals/README.md)

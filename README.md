# Agentic AI Training Course

A comprehensive, hands-on training course for building agentic AI systems using LlamaIndex, LangChain, LangGraph, Chroma, and Superlinked - **100% locally runnable**.

## 🎯 Course Overview

This course takes you from basic LLM interactions to building sophisticated multi-agent systems. Each module builds upon the previous one, progressively adding functionality and complexity.

### What You'll Learn

- Set up and run local LLMs (Ollama)
- Build RAG (Retrieval Augmented Generation) systems
- Work with vector databases (Chroma)
- Create custom embeddings with Superlinked
- Develop autonomous agents with LangChain
- Design complex workflows with LangGraph
- Orchestrate multi-agent systems

## 📚 Course Structure

### Module 1: Setup and Basics
**Goal**: Get your local environment running and make your first LLM calls

- Installing Ollama and running local LLMs
- Basic LangChain setup
- Simple prompt templates
- First conversation with a local model

**Key Concepts**: Local LLMs, Prompting, Basic chains

---

### Module 2: RAG Fundamentals with LlamaIndex
**Goal**: Build your first Retrieval Augmented Generation system

- Document loading and parsing
- Creating vector indexes
- Simple query engines
- Context-aware responses

**Key Concepts**: RAG, Document loaders, Embeddings, Query engines

---

### Module 3: Vector Databases
**Goal**: Persist and manage embeddings efficiently

- Setting up Chroma for vector storage
- Using Superlinked for custom embeddings
- Semantic search
- Hybrid search strategies

**Key Concepts**: Vector databases, Persistence, Semantic similarity

---

### Module 4: Simple Agents
**Goal**: Create autonomous agents that can use tools

- Understanding the agent pattern
- Creating custom tools
- Agent executors
- Reasoning and action (ReAct)

**Key Concepts**: Agents, Tools, ReAct, Autonomous behavior

---

### Module 5: Complex Workflows with LangGraph
**Goal**: Design sophisticated, stateful AI workflows

- State graphs and nodes
- Conditional edges
- Multi-step reasoning
- Human-in-the-loop patterns

**Key Concepts**: State machines, Graphs, Conditional logic, Workflows

---

### Module 6: Advanced Multi-Agent System
**Goal**: Build a complete agentic system with collaboration

- Multi-agent architectures
- Shared memory and state
- Agent communication
- Supervisor patterns
- Complete end-to-end example

**Key Concepts**: Multi-agent systems, Collaboration, Orchestration

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- 8GB+ RAM (16GB recommended for better performance)
- Windows or Linux
- Internet connection (only for initial setup)

### Installation

1. **Clone this repository**
```bash
git clone <repository-url>
cd langXcourse
```

2. **Create a virtual environment**

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Install Ollama**

- **Linux**:
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```
- **Windows**: Download from https://ollama.com/download

5. **Pull a local model**
```bash
ollama pull llama3.2
ollama pull nomic-embed-text  # For embeddings
```

### Verify Installation

```bash
python verify_setup.py
```

## 📖 How to Use This Course

1. **Follow the modules in order** - Each builds on the previous
2. **Run the examples** - All code is executable
3. **Experiment** - Modify examples to deepen understanding
4. **Check solutions** - Each module has solution files

### Running Examples

Each module contains numbered examples. Run them in order:

```bash
cd module_1_basics
python 01_hello_llm.py
python 02_simple_chain.py
# ... and so on
```

## 🛠️ Technology Stack

- **LangChain**: Agent framework and chains
- **LlamaIndex**: RAG and data framework
- **LangGraph**: Workflow orchestration
- **Chroma**: Vector database
- **Superlinked**: Advanced embeddings
- **Ollama**: Local LLM runtime

## 💡 Why Local?

- **Privacy**: Your data never leaves your machine
- **Cost**: No API fees
- **Speed**: No network latency
- **Learning**: Understand how everything works
- **Reliability**: No rate limits or outages

## 📋 Course Progression

```
Module 1: Hello World → Simple Chains
         ↓
Module 2: Document Loading → RAG System
         ↓
Module 3: Vector Storage → Semantic Search
         ↓
Module 4: First Agent → Tool Usage
         ↓
Module 5: State Graphs → Complex Workflows
         ↓
Module 6: Multi-Agent System → Complete Application
```

## 🎓 Learning Outcomes

By the end of this course, you'll be able to:

- ✅ Set up and run completely local AI systems
- ✅ Build RAG applications for document Q&A
- ✅ Create autonomous agents with custom tools
- ✅ Design complex, stateful workflows
- ✅ Orchestrate multiple agents working together
- ✅ Understand when to use each framework
- ✅ Debug and optimize agentic systems

## 🤝 Getting Help

- Each module has a `README.md` with detailed explanations
- Code comments explain key concepts
- Common issues are documented in `TROUBLESHOOTING.md`

## 📝 License

MIT License - Feel free to use this for learning and teaching!

---

**Ready to start?** Head to [Module 1: Setup and Basics](./module_1_basics/README.md)

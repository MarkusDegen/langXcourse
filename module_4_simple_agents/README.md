# Module 4: Simple Agents with LangChain

## Overview

Agents are AI systems that can reason about problems, make decisions, and use tools to accomplish tasks autonomously. This module teaches you how to build agents using LangChain.

## What is an Agent?

An **agent** is an LLM-powered system that:
1. **Observes**: Takes in a task/question
2. **Thinks**: Reasons about what to do
3. **Acts**: Uses tools to take actions
4. **Repeats**: Continues until task is complete

```
Task → Think → Select Tool → Execute → Observe Result → Think → ...
```

## Agent Components

### 1. **LLM (Brain)**
The decision-making component that reasons about the task.

### 2. **Tools (Hands)**
Functions the agent can call to interact with the world:
- Search the internet
- Read/write files
- Query databases
- Perform calculations
- Run code

### 3. **Memory (Context)**
Keeps track of what the agent has done.

### 4. **Planner (Strategy)**
Decides which tool to use and when.

## Agent Patterns

### ReAct (Reasoning + Acting)
The most common pattern:
1. **Thought**: "I need to find information about X"
2. **Action**: Use search tool
3. **Observation**: Results from tool
4. **Thought**: "Now I can answer"
5. **Final Answer**: Response to user

## Examples

### 01_first_agent.py
**Goal**: Build your first agent

**What you'll learn**:
- Creating simple tools
- Agent initialization
- ReAct pattern
- Agent execution

```bash
python 01_first_agent.py
```

---

### 02_custom_tools.py
**Goal**: Create custom tools for agents

**What you'll learn**:
- Tool decorators
- Tool with parameters
- Error handling in tools
- Tool descriptions

```bash
python 02_custom_tools.py
```

---

### 03_rag_agent.py
**Goal**: Agent with RAG capabilities

**What you'll learn**:
- Combining agents with RAG
- Document query tools
- Multi-tool agents
- Practical applications

```bash
python 03_rag_agent.py
```

---

### 04_agent_memory.py
**Goal**: Agents with conversation memory

**What you'll learn**:
- Stateful agents
- Memory integration
- Context management
- Multi-turn agent interactions

```bash
python 04_agent_memory.py
```

## When to Use Agents

✅ Use agents when:
- Task requires multiple steps
- Need to use external tools
- Decision-making is required
- Task is open-ended

❌ Don't use agents for:
- Simple Q&A (use RAG)
- Single-step tasks
- When you know exact steps

## Tools vs Functions

**Regular Function**:
```python
def add(a, b):
    return a + b
```

**Agent Tool**:
```python
@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""  # Agent sees this!
    return a + b
```

The docstring is critical - it tells the agent what the tool does!

## Prerequisites

- ✅ Completed Modules 1-3
- ✅ Understanding of LangChain basics
- ✅ Ollama running locally

## Common Patterns

### Basic Agent
```python
from langchain.agents import initialize_agent, Tool
from langchain_community.llms import Ollama

llm = Ollama(model="llama3.2")

tools = [
    Tool(
        name="Calculator",
        func=lambda x: eval(x),
        description="Useful for math"
    )
]

agent = initialize_agent(tools, llm, agent="zero-shot-react-description")
agent.run("What is 25 * 4?")
```

### Custom Tool
```python
from langchain.tools import tool

@tool
def search_docs(query: str) -> str:
    """Search documentation for information."""
    # Your implementation
    return "Results..."
```

## Agent Types

1. **Zero-shot ReAct**: Decides tool use on the fly
2. **Conversational**: Maintains chat history
3. **ReAct with Docstore**: Specialized for document search
4. **Self-ask with Search**: Breaks down complex questions

## Key Takeaways

✅ Agents enable autonomous task completion
✅ Tools extend agent capabilities
✅ ReAct pattern combines reasoning and action
✅ Good tool descriptions are essential
✅ Agents can use multiple tools together

---

**Ready for the next module?** → [Module 5: Complex Workflows with LangGraph](../module_5_langgraph_workflows/README.md)

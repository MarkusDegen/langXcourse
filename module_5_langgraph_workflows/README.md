# Module 5: Complex Workflows with LangGraph

## Overview

LangGraph enables building sophisticated, stateful AI workflows as directed graphs. It's perfect for complex multi-step processes, conditional logic, and advanced agent systems.

## What is LangGraph?

**LangGraph** is a library for building stateful, multi-actor applications with LLMs. Think of it as a state machine for AI workflows.

### Key Concepts

- **Nodes**: Functions that process state
- **Edges**: Connections between nodes
- **State**: Data passed between nodes
- **Conditional Edges**: Dynamic routing based on state
- **Cycles**: Loops for iterative processing

## Why LangGraph?

Simple agents are great, but complex applications need:
- ✅ **State management**: Track progress through workflow
- ✅ **Conditional logic**: Different paths based on conditions
- ✅ **Cycles**: Repeat steps until conditions met
- ✅ **Human-in-the-loop**: Pause for human input
- ✅ **Complex orchestration**: Multiple agents coordinating

## Basic Structure

```python
from langgraph.graph import StateGraph

# 1. Define state
class State(TypedDict):
    messages: list
    current_step: str

# 2. Create graph
workflow = StateGraph(State)

# 3. Add nodes
workflow.add_node("node1", function1)
workflow.add_node("node2", function2)

# 4. Add edges
workflow.add_edge("node1", "node2")

# 5. Compile and run
app = workflow.compile()
result = app.invoke(initial_state)
```

## Examples

### 01_basic_graph.py
**Goal**: Create your first state graph

**What you'll learn**:
- Defining state
- Creating nodes
- Connecting with edges
- Running workflows

```bash
python 01_basic_graph.py
```

---

### 02_conditional_edges.py
**Goal**: Dynamic routing with conditional logic

**What you'll learn**:
- Conditional edges
- Routing functions
- Dynamic workflows
- Decision making

```bash
python 02_conditional_edges.py
```

---

### 03_agentic_workflow.py
**Goal**: Build an agentic workflow

**What you'll learn**:
- Agent + graph combination
- Tool-using workflows
- Iterative reasoning
- Complete agentic systems

```bash
python 03_agentic_workflow.py
```

## State Management

State flows through the graph and gets updated by nodes:

```python
def process_node(state: State) -> State:
    # Read from state
    messages = state["messages"]

    # Process
    new_message = do_something(messages)

    # Update state
    state["messages"].append(new_message)
    return state
```

## Conditional Routing

Route to different nodes based on conditions:

```python
def should_continue(state: State) -> str:
    if state["count"] < 5:
        return "continue"
    else:
        return "end"

workflow.add_conditional_edges(
    "node1",
    should_continue,
    {
        "continue": "node2",
        "end": END
    }
)
```

## Use Cases

1. **Multi-step Research**: Search → Analyze → Summarize
2. **Code Generation**: Plan → Write → Test → Fix
3. **Customer Support**: Classify → Route → Resolve
4. **Content Creation**: Research → Draft → Review → Publish
5. **Data Processing**: Extract → Transform → Load → Validate

## Prerequisites

- ✅ Completed Modules 1-4
- ✅ Understanding of agents
- ✅ LangGraph installed

## Key Patterns

### Linear Workflow
```
Start → Step1 → Step2 → Step3 → End
```

### Conditional Workflow
```
       → Path A → Merge
Start →               → End
       → Path B → Merge
```

### Iterative Workflow
```
Start → Process → Check
           ↑         ↓
           └─────────┘  (loop)
              ↓
             End
```

## Key Takeaways

✅ LangGraph enables complex, stateful workflows
✅ Graphs are more flexible than simple chains
✅ Conditional logic creates dynamic behavior
✅ State management tracks progress
✅ Perfect for multi-step agentic systems

---

**Ready for the final module?** → [Module 6: Multi-Agent Systems](../module_6_multi_agent_system/README.md)

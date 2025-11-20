#!/usr/bin/env python3
"""
Example 01: Complete Multi-Agent System

This brings together all course concepts:
- RAG for knowledge (Modules 2-3)
- Specialized agents (Module 4)
- LangGraph orchestration (Module 5)
- Multi-agent collaboration (Module 6)

This example builds a Research Assistant system with multiple agents.

Run: python 01_complete_system.py
"""

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.llms import Ollama
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama as LlamaOllama
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import operator

console = Console()


class ResearchState(TypedDict):
    """State for research system"""
    task: str
    research_results: Annotated[list, operator.add]
    analysis: str
    summary: str
    status: str
    current_agent: str


def setup():
    """Setup all components"""
    console.print("\n[bold cyan]Setting up Multi-Agent Research System...[/bold cyan]\n")

    # Setup LlamaIndex
    Settings.llm = LlamaOllama(model="llama3.2", request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

    # Create knowledge base
    console.print("[yellow]1. Creating knowledge base...[/yellow]")
    documents = [
        Document(text="Agentic AI systems are autonomous agents that can reason, plan, and take actions to accomplish goals. They use LLMs for decision-making."),
        Document(text="RAG (Retrieval Augmented Generation) enhances LLM responses by retrieving relevant context from external knowledge bases before generation."),
        Document(text="LangGraph enables building stateful, multi-actor applications with LLMs using graph-based workflows."),
        Document(text="Vector databases like Chroma store embeddings and enable semantic similarity search for efficient information retrieval."),
        Document(text="Local LLMs with Ollama provide privacy, cost savings, and offline capabilities for AI applications."),
    ]

    knowledge_base = VectorStoreIndex.from_documents(documents)
    query_engine = knowledge_base.as_query_engine()

    console.print("[green]✓ Knowledge base created[/green]\n")

    return query_engine


def create_researcher_agent(query_engine):
    """Create a research agent"""
    console.print("[yellow]2. Creating Researcher Agent...[/yellow]")

    llm = Ollama(model="llama3.2", temperature=0.7)

    @tool
    def search_knowledge(query: str) -> str:
        """Search the knowledge base for information."""
        response = query_engine.query(query)
        return str(response)

    @tool
    def web_search_simulation(query: str) -> str:
        """Simulate web search (placeholder - would use real API)."""
        return f"Search results for '{query}': Found relevant information about {query}."

    tools = [search_knowledge, web_search_simulation]

    prompt = PromptTemplate.from_template(
        """You are a Research Agent. Your job is to find information.

Tools: {tools}
Tool Names: {tool_names}

Question: {input}
Thought: {agent_scratchpad}

Use tools to find information, then provide a concise summary."""
    )

    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=3
    )

    console.print("[green]✓ Researcher Agent ready[/green]\n")
    return agent_executor


def create_analyzer_agent():
    """Create an analysis agent"""
    console.print("[yellow]3. Creating Analyzer Agent...[/yellow]")

    llm = Ollama(model="llama3.2", temperature=0.3)

    def analyze(research_results: list) -> str:
        """Analyze research results"""
        combined = "\n".join(research_results)
        prompt = f"Analyze these research findings and extract key insights:\n\n{combined}"
        return llm.invoke(prompt)

    console.print("[green]✓ Analyzer Agent ready[/green]\n")
    return analyze


def create_writer_agent():
    """Create a writing agent"""
    console.print("[yellow]4. Creating Writer Agent...[/yellow]")

    llm = Ollama(model="llama3.2", temperature=0.7)

    def write_summary(analysis: str, task: str) -> str:
        """Write a summary based on analysis"""
        prompt = f"Based on this analysis:\n{analysis}\n\nWrite a clear, concise summary answering: {task}"
        return llm.invoke(prompt)

    console.print("[green]✓ Writer Agent ready[/green]\n")
    return write_summary


def build_multi_agent_system():
    """Build the complete multi-agent system"""
    console.print("\n[bold cyan]Building Multi-Agent Workflow...[/bold cyan]\n")

    # Setup components
    query_engine = setup()
    researcher = create_researcher_agent(query_engine)
    analyzer = create_analyzer_agent()
    writer = create_writer_agent()

    # Define workflow nodes
    def research_node(state: ResearchState) -> ResearchState:
        console.print("\n[blue]→ Research Agent working...[/blue]")
        result = researcher.invoke({"input": state["task"]})
        return {
            "research_results": [result["output"]],
            "current_agent": "researcher",
            "status": "researched"
        }

    def analyze_node(state: ResearchState) -> ResearchState:
        console.print("\n[magenta]→ Analyzer Agent working...[/magenta]")
        analysis = analyzer(state["research_results"])
        return {
            "analysis": analysis,
            "current_agent": "analyzer",
            "status": "analyzed"
        }

    def write_node(state: ResearchState) -> ResearchState:
        console.print("\n[cyan]→ Writer Agent working...[/cyan]")
        summary = writer(state["analysis"], state["task"])
        return {
            "summary": summary,
            "current_agent": "writer",
            "status": "complete"
        }

    # Build the graph
    workflow = StateGraph(ResearchState)

    workflow.add_node("research", research_node)
    workflow.add_node("analyze", analyze_node)
    workflow.add_node("write", write_node)

    # Define the flow
    workflow.set_entry_point("research")
    workflow.add_edge("research", "analyze")
    workflow.add_edge("analyze", "write")
    workflow.add_edge("write", END)

    app = workflow.compile()

    console.print("[green]✓ Multi-Agent System ready![/green]\n")
    console.print("="*60 + "\n")

    return app


def demonstrate_system():
    """Demonstrate the complete system"""
    console.print(Panel.fit(
        "[bold]Module 6: Complete Multi-Agent Research System[/bold]\n"
        "Integrating: RAG + Agents + LangGraph + Multi-Agent Collaboration",
        border_style="blue"
    ))

    # Build system
    system = build_multi_agent_system()

    # Test tasks
    research_tasks = [
        "What is agentic AI and how does it work?",
        "Explain the benefits of using local LLMs",
    ]

    for i, task in enumerate(research_tasks, 1):
        console.print(f"\n[bold yellow]Task {i}:[/bold yellow] {task}\n")

        # Initialize state
        initial_state = {
            "task": task,
            "research_results": [],
            "analysis": "",
            "summary": "",
            "status": "pending",
            "current_agent": "none"
        }

        # Run the system
        try:
            final_state = system.invoke(initial_state)

            # Display results
            table = Table(title="Multi-Agent System Results", show_header=True)
            table.add_column("Stage", style="cyan")
            table.add_column("Output", style="white", overflow="fold")

            table.add_row("Research", final_state["research_results"][0][:100] + "...")
            table.add_row("Analysis", final_state["analysis"][:100] + "...")
            table.add_row("Summary", final_state["summary"][:200] + "...")

            console.print("\n")
            console.print(table)

            console.print(f"\n[green]✓ Task completed with status: {final_state['status']}[/green]")

        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")

        console.print("\n" + "="*60)

    # Final summary
    console.print("\n[bold green]🎉 Multi-Agent System Demonstration Complete![/bold green]\n")

    console.print(Panel(
        "[bold]Course Completion Summary[/bold]\n\n"
        "You've successfully learned:\n"
        "✓ Module 1: LLM Basics & LangChain\n"
        "✓ Module 2: RAG with LlamaIndex\n"
        "✓ Module 3: Vector Databases (Chroma)\n"
        "✓ Module 4: Simple Agents\n"
        "✓ Module 5: LangGraph Workflows\n"
        "✓ Module 6: Multi-Agent Systems\n\n"
        "[cyan]You can now build sophisticated agentic AI systems![/cyan]",
        border_style="green"
    ))

    console.print("\n[yellow]What's Next?[/yellow]")
    console.print("  • Build your own multi-agent applications")
    console.print("  • Experiment with different agent architectures")
    console.print("  • Add more specialized agents")
    console.print("  • Integrate with real-world data sources")
    console.print("  • Deploy your systems locally or in production")
    console.print("\n[cyan]Happy building! 🚀[/cyan]\n")


def main():
    """Run the complete system demonstration"""
    try:
        demonstrate_system()

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")

        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  1. Ensure Ollama is running")
        console.print("  2. Check that models are pulled:")
        console.print("     ollama pull llama3.2")
        console.print("     ollama pull nomic-embed-text")
        console.print("  3. Ensure all dependencies are installed")


if __name__ == "__main__":
    main()

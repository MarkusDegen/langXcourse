#!/usr/bin/env python3
"""
Example 02: Agentic Workflow - Combining Agents with Graphs

This example demonstrates:
- Conditional edges
- Agent-powered nodes
- Iterative workflows
- Complex decision making

Run: python 02_agentic_workflow.py
"""

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_community.llms import Ollama
from rich.console import Console
from rich.panel import Panel
import operator

console = Console()


class AgentState(TypedDict):
    """State for agentic workflow"""
    task: str
    plan: str
    execution_log: Annotated[list, operator.add]
    result: str
    iteration: int
    status: str


def conditional_workflow():
    """Workflow with conditional logic"""
    console.print("\n[bold cyan]Example 1: Conditional Workflow[/bold cyan]\n")

    def analyze_task(state: AgentState) -> AgentState:
        console.print("[yellow]→ Analyzing task...[/yellow]")
        task = state["task"]

        # Simple classification
        if "calculate" in task.lower() or "math" in task.lower():
            category = "math"
        elif "write" in task.lower() or "create" in task.lower():
            category = "creative"
        else:
            category = "general"

        return {
            "execution_log": [f"Categorized as: {category}"],
            "status": category
        }

    def math_handler(state: AgentState) -> AgentState:
        console.print("[blue]→ Handling math task...[/blue]")
        return {
            "execution_log": ["Executed math handler"],
            "result": "Math calculation completed: 42"
        }

    def creative_handler(state: AgentState) -> AgentState:
        console.print("[magenta]→ Handling creative task...[/magenta]")
        return {
            "execution_log": ["Executed creative handler"],
            "result": "Creative content generated successfully"
        }

    def general_handler(state: AgentState) -> AgentState:
        console.print("[cyan]→ Handling general task...[/cyan]")
        return {
            "execution_log": ["Executed general handler"],
            "result": "General task completed"
        }

    def finalize(state: AgentState) -> AgentState:
        console.print("[green]→ Finalizing...[/green]")
        return {
            "execution_log": ["Task finalized"],
            "status": "complete"
        }

    # Routing function
    def route_task(state: AgentState) -> str:
        """Route to appropriate handler based on status"""
        return state["status"]

    # Build graph
    workflow = StateGraph(AgentState)

    workflow.add_node("analyze", analyze_task)
    workflow.add_node("math", math_handler)
    workflow.add_node("creative", creative_handler)
    workflow.add_node("general", general_handler)
    workflow.add_node("finalize", finalize)

    workflow.set_entry_point("analyze")

    # Conditional routing
    workflow.add_conditional_edges(
        "analyze",
        route_task,
        {
            "math": "math",
            "creative": "creative",
            "general": "general"
        }
    )

    # All paths lead to finalize
    workflow.add_edge("math", "finalize")
    workflow.add_edge("creative", "finalize")
    workflow.add_edge("general", "finalize")
    workflow.add_edge("finalize", END)

    app = workflow.compile()

    # Test different tasks
    test_tasks = [
        "Calculate 25 * 8",
        "Write a short poem",
        "Tell me about AI"
    ]

    for task in test_tasks:
        console.print(f"\n[yellow]Task:[/yellow] {task}\n")

        state = {
            "task": task,
            "plan": "",
            "execution_log": [],
            "result": "",
            "iteration": 0,
            "status": ""
        }

        result = app.invoke(state)

        console.print(Panel(
            f"Result: {result['result']}\n"
            f"Status: {result['status']}\n\n"
            f"Execution Log:\n" + "\n".join(f"  • {log}" for log in result['execution_log']),
            title="Workflow Result",
            border_style="green"
        ))


def research_workflow():
    """Research agent with iterative refinement"""
    console.print("\n\n[bold cyan]Example 2: Iterative Research Workflow[/bold cyan]\n")

    llm = Ollama(model="llama3.2", temperature=0.7)

    def plan_research(state: AgentState) -> AgentState:
        console.print("[yellow]→ Planning research...[/yellow]")

        prompt = f"Create a brief research plan for: {state['task']}. List 2-3 key areas to investigate."
        plan = llm.invoke(prompt)

        return {
            "plan": plan,
            "execution_log": ["Research plan created"],
            "iteration": 1
        }

    def conduct_research(state: AgentState) -> AgentState:
        console.print(f"[yellow]→ Conducting research (iteration {state['iteration']})...[/yellow]")

        prompt = f"Based on this plan: {state['plan']}\nProvide brief research findings about: {state['task']}"
        findings = llm.invoke(prompt)

        return {
            "result": findings[:200] + "...",  # Truncate for display
            "execution_log": [f"Research iteration {state['iteration']} completed"]
        }

    def should_continue(state: AgentState) -> str:
        """Decide whether to continue research"""
        if state["iteration"] >= 2:
            return "finalize"
        return "continue"

    def iterate(state: AgentState) -> AgentState:
        console.print("[blue]→ Preparing next iteration...[/blue]")
        return {
            "iteration": state["iteration"] + 1,
            "execution_log": ["Preparing next research iteration"]
        }

    def finalize_research(state: AgentState) -> AgentState:
        console.print("[green]→ Finalizing research...[/green]")
        return {
            "execution_log": ["Research finalized"],
            "status": "complete"
        }

    # Build workflow
    workflow = StateGraph(AgentState)

    workflow.add_node("plan", plan_research)
    workflow.add_node("research", conduct_research)
    workflow.add_node("iterate", iterate)
    workflow.add_node("finalize", finalize_research)

    workflow.set_entry_point("plan")
    workflow.add_edge("plan", "research")

    # Conditional: continue or finalize
    workflow.add_conditional_edges(
        "research",
        should_continue,
        {
            "continue": "iterate",
            "finalize": "finalize"
        }
    )

    # Loop back
    workflow.add_edge("iterate", "research")
    workflow.add_edge("finalize", END)

    app = workflow.compile()

    # Run research workflow
    console.print("[cyan]Starting research workflow...[/cyan]\n")

    state = {
        "task": "the benefits of local LLMs",
        "plan": "",
        "execution_log": [],
        "result": "",
        "iteration": 0,
        "status": ""
    }

    result = app.invoke(state)

    console.print("\n[green]Research complete![/green]")
    console.print(Panel(
        f"Iterations: {result['iteration']}\n\n"
        f"Plan:\n{result['plan'][:150]}...\n\n"
        f"Findings:\n{result['result']}\n\n"
        f"Execution steps: {len(result['execution_log'])}",
        title="Research Results",
        border_style="green"
    ))


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 5, Example 02: Agentic Workflows[/bold]\n"
        "Combining agents with graph-based workflows",
        border_style="blue"
    ))

    try:
        conditional_workflow()
        research_workflow()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Module 5 Complete![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Conditional edges enable dynamic routing")
        console.print("  • Graphs can include loops for iteration")
        console.print("  • LLMs can power decision nodes")
        console.print("  • Complex workflows combine multiple patterns")
        console.print("  • State tracks progress through iterations")
        console.print("\n[bold yellow]🎉 LangGraph Workflows completed![/bold yellow]")
        console.print("\n[cyan]Final Module:[/cyan] Multi-Agent Systems")
        console.print("  cd ../module_6_multi_agent_system")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

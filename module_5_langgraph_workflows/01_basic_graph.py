#!/usr/bin/env python3
"""
Example 01: Basic Graph - Introduction to LangGraph

This example demonstrates:
- Creating state graphs
- Defining nodes and edges
- Running workflows
- Understanding state flow

Run: python 01_basic_graph.py
"""

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.panel import Panel
import operator

console = Console()


class State(TypedDict):
    """State that flows through the graph"""
    messages: Annotated[list, operator.add]  # Automatically append to list
    count: int
    result: str


def simple_linear_graph():
    """Create a simple linear workflow"""
    console.print("\n[bold cyan]Example 1: Simple Linear Graph[/bold cyan]\n")

    # Define nodes (functions that process state)
    def step1(state: State) -> State:
        console.print("[yellow]→ Executing Step 1[/yellow]")
        return {
            "messages": ["Step 1 completed"],
            "count": 1
        }

    def step2(state: State) -> State:
        console.print("[yellow]→ Executing Step 2[/yellow]")
        return {
            "messages": ["Step 2 completed"],
            "count": state["count"] + 1
        }

    def step3(state: State) -> State:
        console.print("[yellow]→ Executing Step 3[/yellow]")
        return {
            "messages": ["Step 3 completed"],
            "count": state["count"] + 1,
            "result": "Workflow completed!"
        }

    # Create graph
    workflow = StateGraph(State)

    # Add nodes
    workflow.add_node("step1", step1)
    workflow.add_node("step2", step2)
    workflow.add_node("step3", step3)

    # Add edges (define flow)
    workflow.set_entry_point("step1")
    workflow.add_edge("step1", "step2")
    workflow.add_edge("step2", "step3")
    workflow.add_edge("step3", END)

    # Compile
    app = workflow.compile()

    console.print("[cyan]Starting workflow...[/cyan]\n")

    # Run
    initial_state = {"messages": [], "count": 0, "result": ""}
    final_state = app.invoke(initial_state)

    # Display results
    console.print("\n[green]Workflow completed![/green]\n")
    console.print(Panel(
        f"Messages: {final_state['messages']}\n"
        f"Count: {final_state['count']}\n"
        f"Result: {final_state['result']}",
        title="Final State",
        border_style="green"
    ))


def processing_pipeline():
    """Create a data processing pipeline"""
    console.print("\n\n[bold cyan]Example 2: Data Processing Pipeline[/bold cyan]\n")

    def load_data(state: State) -> State:
        console.print("[yellow]→ Loading data...[/yellow]")
        return {
            "messages": ["Loaded: data.txt"],
            "result": "Sample data content"
        }

    def transform_data(state: State) -> State:
        console.print("[yellow]→ Transforming data...[/yellow]")
        transformed = state["result"].upper()
        return {
            "messages": ["Transformed data"],
            "result": transformed
        }

    def validate_data(state: State) -> State:
        console.print("[yellow]→ Validating data...[/yellow]")
        is_valid = len(state["result"]) > 0
        return {
            "messages": [f"Validation: {'✓ Passed' if is_valid else '✗ Failed'}"],
            "count": 1 if is_valid else 0
        }

    def save_data(state: State) -> State:
        console.print("[yellow]→ Saving data...[/yellow]")
        return {
            "messages": ["Data saved successfully"]
        }

    # Build pipeline
    workflow = StateGraph(State)

    workflow.add_node("load", load_data)
    workflow.add_node("transform", transform_data)
    workflow.add_node("validate", validate_data)
    workflow.add_node("save", save_data)

    workflow.set_entry_point("load")
    workflow.add_edge("load", "transform")
    workflow.add_edge("transform", "validate")
    workflow.add_edge("validate", "save")
    workflow.add_edge("save", END)

    app = workflow.compile()

    console.print("[cyan]Running pipeline...[/cyan]\n")

    result = app.invoke({"messages": [], "count": 0, "result": ""})

    console.print("\n[green]Pipeline complete![/green]\n")
    console.print("Steps executed:")
    for msg in result["messages"]:
        console.print(f"  • {msg}")


def branching_graph():
    """Graph with multiple paths"""
    console.print("\n\n[bold cyan]Example 3: Branching Workflow[/bold cyan]\n")

    def start(state: State) -> State:
        console.print("[yellow]→ Starting process[/yellow]")
        return {"messages": ["Process started"]}

    def path_a(state: State) -> State:
        console.print("[blue]→ Taking Path A[/blue]")
        return {"messages": ["Path A executed"]}

    def path_b(state: State) -> State:
        console.print("[magenta]→ Taking Path B[/magenta]")
        return {"messages": ["Path B executed"]}

    def merge(state: State) -> State:
        console.print("[yellow]→ Merging paths[/yellow]")
        return {"messages": ["Paths merged"], "result": "Complete"}

    workflow = StateGraph(State)

    workflow.add_node("start", start)
    workflow.add_node("path_a", path_a)
    workflow.add_node("path_b", path_b)
    workflow.add_node("merge", merge)

    workflow.set_entry_point("start")
    # Both paths execute
    workflow.add_edge("start", "path_a")
    workflow.add_edge("start", "path_b")
    # Both converge to merge
    workflow.add_edge("path_a", "merge")
    workflow.add_edge("path_b", "merge")
    workflow.add_edge("merge", END)

    app = workflow.compile()

    console.print("[cyan]Executing branching workflow...[/cyan]\n")

    result = app.invoke({"messages": [], "count": 0, "result": ""})

    console.print("\n[green]Workflow complete![/green]")
    console.print(Panel("\n".join(result["messages"]), title="Execution Log"))


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 5, Example 01: Basic Graph[/bold]\n"
        "Introduction to LangGraph workflows",
        border_style="blue"
    ))

    try:
        simple_linear_graph()
        processing_pipeline()
        branching_graph()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Graphs consist of nodes (functions) and edges (connections)")
        console.print("  • State flows through the graph and gets updated")
        console.print("  • Linear workflows execute sequentially")
        console.print("  • Branching enables parallel processing")
        console.print("  • StateGraph provides structure for complex workflows")
        console.print("\n[yellow]Next:[/yellow] Run 02_conditional_edges.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

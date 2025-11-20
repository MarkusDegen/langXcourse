#!/usr/bin/env python3
"""
Example 01: First Agent - Introduction to Agents

This example demonstrates:
- Creating simple tools
- Building your first agent
- Understanding ReAct pattern
- Agent reasoning process

Run: python 01_first_agent.py
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.llms import Ollama
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from rich.console import Console
from rich.panel import Panel
import datetime

console = Console()


def get_current_time(dummy: str = "") -> str:
    """Get the current time"""
    return datetime.datetime.now().strftime("%H:%M:%S")


def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression"""
    try:
        # Simple calculator (be careful with eval in production!)
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def get_word_length(word: str) -> str:
    """Get the length of a word"""
    return str(len(word.strip()))


def simple_agent():
    """Create a simple agent with basic tools"""
    console.print("\n[bold cyan]Example 1: Simple Agent with Tools[/bold cyan]\n")

    # Initialize LLM
    llm = Ollama(model="llama3.2", temperature=0)

    # Create tools
    tools = [
        Tool(
            name="Calculator",
            func=calculate,
            description="Useful for performing mathematical calculations. Input should be a valid math expression like '2 + 2' or '10 * 5'."
        ),
        Tool(
            name="CurrentTime",
            func=get_current_time,
            description="Returns the current time. No input needed."
        ),
        Tool(
            name="WordLength",
            func=get_word_length,
            description="Returns the length of a word. Input should be a single word."
        ),
    ]

    # Create ReAct prompt
    prompt = PromptTemplate.from_template(
        """Answer the following question as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""
    )

    # Create agent
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )

    # Test questions
    questions = [
        "What is 15 multiplied by 8?",
        "What time is it now?",
        "How many letters are in the word 'artificial'?",
    ]

    for question in questions:
        console.print(f"\n[yellow]Question:[/yellow] {question}\n")

        try:
            result = agent_executor.invoke({"input": question})
            console.print(Panel(
                result['output'],
                title="Agent's Answer",
                border_style="green"
            ))
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")

        console.print("\n" + "-"*60 + "\n")


def multi_step_reasoning():
    """Agent that requires multi-step reasoning"""
    console.print("\n[bold cyan]Example 2: Multi-Step Reasoning[/bold cyan]\n")

    llm = Ollama(model="llama3.2", temperature=0)

    # Define knowledge base
    facts = {
        "python_release": "Python 3.0 was released in 2008",
        "javascript_release": "JavaScript was released in 1995",
        "rust_release": "Rust 1.0 was released in 2015",
    }

    def get_fact(key: str) -> str:
        """Retrieve a fact from the knowledge base"""
        key = key.strip().lower()
        return facts.get(key, "Fact not found")

    tools = [
        Tool(
            name="Calculator",
            func=calculate,
            description="Performs mathematical calculations"
        ),
        Tool(
            name="GetFact",
            func=get_fact,
            description="Retrieves facts. Input should be one of: python_release, javascript_release, rust_release"
        ),
    ]

    prompt = PromptTemplate.from_template(
        """Answer the question using available tools.

Tools:
{tools}

Format:
Question: {input}
Thought: think about what to do
Action: [{tool_names}]
Action Input: input for the tool
Observation: result
... repeat as needed ...
Thought: I have the answer
Final Answer: your answer

Question: {input}
{agent_scratchpad}"""
    )

    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=10)

    question = "How many years passed between JavaScript and Rust releases?"
    console.print(f"[yellow]Complex Question:[/yellow] {question}\n")
    console.print("[dim]This requires: 1) Getting facts, 2) Calculating difference[/dim]\n")

    try:
        result = agent_executor.invoke({"input": question})
        console.print(Panel(result['output'], title="Final Answer", border_style="green"))
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 4, Example 01: First Agent[/bold]\n"
        "Building autonomous agents with tools",
        border_style="blue"
    ))

    try:
        simple_agent()
        multi_step_reasoning()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Agents combine LLMs with tools for autonomous action")
        console.print("  • ReAct pattern: Reason → Act → Observe → Repeat")
        console.print("  • Tool descriptions guide agent decisions")
        console.print("  • Agents can perform multi-step reasoning")
        console.print("  • Verbose mode shows agent's thinking process")
        console.print("\n[yellow]Next:[/yellow] Run 02_custom_tools.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

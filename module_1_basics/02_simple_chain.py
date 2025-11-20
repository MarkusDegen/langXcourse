#!/usr/bin/env python3
"""
Example 02: Simple Chain - Introduction to LangChain

This example demonstrates:
- Using LangChain with Ollama
- Creating simple chains
- LangChain Expression Language (LCEL)

Run: python 02_simple_chain.py
"""

from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rich.console import Console
from rich.panel import Panel

console = Console()


def basic_langchain_call():
    """Use LangChain to call Ollama"""
    console.print("\n[bold cyan]Example 1: Basic LangChain Call[/bold cyan]\n")

    # Initialize the LLM
    llm = Ollama(model="llama3.2")

    # Simple invoke
    question = "What is the capital of France?"
    console.print(f"[yellow]Question:[/yellow] {question}\n")

    response = llm.invoke(question)

    console.print(Panel(response, title="Response", border_style="green"))


def simple_chain_lcel():
    """Create a simple chain using LangChain Expression Language"""
    console.print("\n\n[bold cyan]Example 2: Simple Chain with LCEL[/bold cyan]\n")

    # Initialize LLM
    llm = Ollama(model="llama3.2")

    # Create a prompt template
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful AI assistant. Answer this question concisely: {question}"
    )

    # Create a chain: prompt -> llm -> output parser
    chain = prompt | llm | StrOutputParser()

    # Use the chain
    question = "Explain what a neural network is in one sentence."
    console.print(f"[yellow]Question:[/yellow] {question}\n")

    response = chain.invoke({"question": question})

    console.print(Panel(response, title="Chain Response", border_style="green"))

    console.print("\n[dim]Note: The | operator chains components together![/dim]")


def multi_step_chain():
    """Create a multi-step chain"""
    console.print("\n\n[bold cyan]Example 3: Multi-Step Chain[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Step 1: Generate a topic
    topic_prompt = ChatPromptTemplate.from_template(
        "Give me one random topic about technology. Just the topic name, nothing else."
    )
    topic_chain = topic_prompt | llm | StrOutputParser()

    console.print("[yellow]Step 1:[/yellow] Generating a random topic...\n")
    topic = topic_chain.invoke({})
    console.print(f"[green]Topic:[/green] {topic}\n")

    # Step 2: Write about that topic
    article_prompt = ChatPromptTemplate.from_template(
        "Write a brief 2-sentence explanation of: {topic}"
    )
    article_chain = article_prompt | llm | StrOutputParser()

    console.print("[yellow]Step 2:[/yellow] Writing about the topic...\n")
    article = article_chain.invoke({"topic": topic})
    console.print(Panel(article, title="Generated Article", border_style="green"))


def parallel_chains():
    """Demonstrate running chains in parallel for different perspectives"""
    console.print("\n\n[bold cyan]Example 4: Different Chain Configurations[/bold cyan]\n")

    # Create LLM with different temperatures
    llm_creative = Ollama(model="llama3.2", temperature=0.9)
    llm_factual = Ollama(model="llama3.2", temperature=0.1)

    topic = "quantum computing"

    # Creative chain
    creative_prompt = ChatPromptTemplate.from_template(
        "Write a creative, imaginative sentence about {topic}."
    )
    creative_chain = creative_prompt | llm_creative | StrOutputParser()

    # Factual chain
    factual_prompt = ChatPromptTemplate.from_template(
        "Write a precise, factual sentence about {topic}."
    )
    factual_chain = factual_prompt | llm_factual | StrOutputParser()

    console.print(f"[yellow]Topic:[/yellow] {topic}\n")

    console.print("[cyan]Creative response (temp=0.9):[/cyan]")
    creative_response = creative_chain.invoke({"topic": topic})
    console.print(f"[green]{creative_response}[/green]\n")

    console.print("[cyan]Factual response (temp=0.1):[/cyan]")
    factual_response = factual_chain.invoke({"topic": topic})
    console.print(f"[green]{factual_response}[/green]")


def chain_with_multiple_inputs():
    """Create a chain that takes multiple inputs"""
    console.print("\n\n[bold cyan]Example 5: Chain with Multiple Inputs[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Prompt with multiple variables
    prompt = ChatPromptTemplate.from_template(
        "You are a {role}. Explain {concept} to a {audience} in 2 sentences."
    )

    chain = prompt | llm | StrOutputParser()

    # Invoke with multiple inputs
    inputs = {
        "role": "friendly teacher",
        "concept": "machine learning",
        "audience": "10-year-old child"
    }

    console.print(f"[yellow]Role:[/yellow] {inputs['role']}")
    console.print(f"[yellow]Concept:[/yellow] {inputs['concept']}")
    console.print(f"[yellow]Audience:[/yellow] {inputs['audience']}\n")

    response = chain.invoke(inputs)

    console.print(Panel(response, title="Tailored Explanation", border_style="green"))


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 1, Example 02: Simple Chains[/bold]\n"
        "Learn how to use LangChain to build composable chains",
        border_style="blue"
    ))

    try:
        basic_langchain_call()
        simple_chain_lcel()
        multi_step_chain()
        parallel_chains()
        chain_with_multiple_inputs()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ All examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • LangChain provides abstractions over LLMs")
        console.print("  • LCEL (|) makes chaining components intuitive")
        console.print("  • Chains are composable and reusable")
        console.print("  • Prompt templates separate logic from data")
        console.print("  • Temperature affects response style")
        console.print("\n[yellow]Next:[/yellow] Run 03_prompt_templates.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  1. Ensure Ollama is running: ollama serve")
        console.print("  2. Check model is installed: ollama list")
        console.print("  3. Install requirements: pip install -r ../requirements.txt")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example 01: Hello LLM - Your First Local LLM Call

This example demonstrates:
- Using Ollama to run a local LLM
- Making a simple prompt/response call
- Understanding model parameters

Run: python 01_hello_llm.py
"""

import ollama
from rich.console import Console
from rich.panel import Panel

console = Console()


def simple_call():
    """Make the simplest possible LLM call"""
    console.print("\n[bold cyan]Example 1: Simple LLM Call[/bold cyan]\n")

    prompt = "What is agentic AI in one sentence?"

    console.print(f"[yellow]Prompt:[/yellow] {prompt}\n")
    console.print("[dim]Calling local LLM...[/dim]\n")

    # Make the call to Ollama
    response = ollama.chat(
        model='llama3.2',
        messages=[
            {
                'role': 'user',
                'content': prompt,
            },
        ]
    )

    answer = response['message']['content']
    console.print(Panel(answer, title="Response", border_style="green"))


def call_with_parameters():
    """Demonstrate different model parameters"""
    console.print("\n\n[bold cyan]Example 2: Using Model Parameters[/bold cyan]\n")

    prompt = "Write a short poem about AI."

    # Try with different temperature settings
    temperatures = [0.0, 0.7, 1.5]

    for temp in temperatures:
        console.print(f"\n[yellow]Temperature: {temp}[/yellow]")
        console.print("[dim](Lower = more deterministic, Higher = more creative)[/dim]\n")

        response = ollama.chat(
            model='llama3.2',
            messages=[{'role': 'user', 'content': prompt}],
            options={
                'temperature': temp,
                'num_predict': 100,  # Limit tokens for demo
            }
        )

        answer = response['message']['content']
        console.print(f"[green]{answer}[/green]")


def streaming_response():
    """Demonstrate streaming responses"""
    console.print("\n\n[bold cyan]Example 3: Streaming Response[/bold cyan]\n")

    prompt = "Explain what a vector database is."
    console.print(f"[yellow]Prompt:[/yellow] {prompt}\n")
    console.print("[green]Response (streaming):[/green] ", end="")

    # Stream the response token by token
    stream = ollama.chat(
        model='llama3.2',
        messages=[{'role': 'user', 'content': prompt}],
        stream=True,
    )

    for chunk in stream:
        content = chunk['message']['content']
        console.print(content, end="")

    console.print("\n")


def multi_turn_conversation():
    """Demonstrate a multi-turn conversation"""
    console.print("\n\n[bold cyan]Example 4: Multi-Turn Conversation[/bold cyan]\n")

    # Maintain conversation history
    messages = []

    # Turn 1
    user_msg_1 = "What are the three primary colors?"
    messages.append({'role': 'user', 'content': user_msg_1})

    console.print(f"[yellow]User:[/yellow] {user_msg_1}")

    response_1 = ollama.chat(model='llama3.2', messages=messages)
    assistant_msg_1 = response_1['message']['content']
    messages.append({'role': 'assistant', 'content': assistant_msg_1})

    console.print(f"[green]Assistant:[/green] {assistant_msg_1}\n")

    # Turn 2 - reference previous context
    user_msg_2 = "What color do you get if you mix the first two?"
    messages.append({'role': 'user', 'content': user_msg_2})

    console.print(f"[yellow]User:[/yellow] {user_msg_2}")

    response_2 = ollama.chat(model='llama3.2', messages=messages)
    assistant_msg_2 = response_2['message']['content']
    messages.append({'role': 'assistant', 'content': assistant_msg_2})

    console.print(f"[green]Assistant:[/green] {assistant_msg_2}\n")

    console.print("[dim]Note: The model remembers context from the conversation![/dim]")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 1, Example 01: Hello LLM[/bold]\n"
        "Your first steps with local LLMs using Ollama",
        border_style="blue"
    ))

    try:
        # Run all examples
        simple_call()
        call_with_parameters()
        streaming_response()
        multi_turn_conversation()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed successfully![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Ollama makes running local LLMs simple")
        console.print("  • Temperature controls creativity vs determinism")
        console.print("  • Streaming improves perceived responsiveness")
        console.print("  • Message history enables context awareness")
        console.print("\n[yellow]Next:[/yellow] Run 02_simple_chain.py to learn about LangChain")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  1. Ensure Ollama is running: ollama serve")
        console.print("  2. Check model is installed: ollama list")
        console.print("  3. Pull model if needed: ollama pull llama3.2")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example 04: Conversation Memory - Maintaining Context

This example demonstrates:
- Conversation buffer memory
- Conversation summary memory
- Memory management strategies
- Building chatbots with context

Run: python 04_conversation_memory.py
"""

from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory
from langchain.chains import ConversationChain
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()


def basic_conversation_memory():
    """Simple conversation with memory"""
    console.print("\n[bold cyan]Example 1: Basic Conversation Memory[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Create memory
    memory = ConversationBufferMemory(return_messages=True)

    # Create a conversation chain
    conversation = ConversationChain(
        llm=llm,
        memory=memory,
        verbose=False
    )

    # Have a conversation
    turns = [
        "Hi! My name is Alice and I love programming.",
        "What's my name?",
        "What do I love?",
    ]

    for turn in turns:
        console.print(f"[yellow]User:[/yellow] {turn}")
        response = conversation.predict(input=turn)
        console.print(f"[green]Assistant:[/green] {response}\n")

    # Show the memory
    console.print("[cyan]Memory contents:[/cyan]")
    console.print(memory.load_memory_variables({}))


def conversation_buffer_window():
    """Using a buffer window to limit memory"""
    console.print("\n\n[bold cyan]Example 2: Conversation Buffer Window[/bold cyan]\n")

    from langchain.memory import ConversationBufferWindowMemory

    llm = Ollama(model="llama3.2")

    # Keep only last 2 exchanges (k=2)
    memory = ConversationBufferWindowMemory(k=2, return_messages=True)

    conversation = ConversationChain(
        llm=llm,
        memory=memory,
        verbose=False
    )

    # Have a longer conversation
    turns = [
        "My favorite color is blue.",
        "My favorite food is pizza.",
        "My favorite animal is a cat.",
        "What's my favorite color?",  # This will be forgotten (outside window)
        "What's my favorite animal?",  # This will be remembered
    ]

    for i, turn in enumerate(turns, 1):
        console.print(f"[yellow]Turn {i}:[/yellow] {turn}")
        response = conversation.predict(input=turn)
        console.print(f"[green]Response:[/green] {response}\n")

    console.print("[dim]Note: With k=2, only last 2 exchanges are remembered![/dim]")


def custom_memory_chain():
    """Build a custom chain with memory"""
    console.print("\n\n[bold cyan]Example 3: Custom Chain with Memory[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Create a custom prompt that uses memory
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant. Use the conversation history to provide context-aware responses."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

    # Manual memory management
    from langchain_core.messages import HumanMessage, AIMessage

    history = []

    def chat(user_input: str) -> str:
        """Chat function with manual history management"""
        # Create chain
        chain = prompt | llm | StrOutputParser()

        # Invoke with history
        response = chain.invoke({
            "history": history,
            "input": user_input
        })

        # Update history
        history.append(HumanMessage(content=user_input))
        history.append(AIMessage(content=response))

        return response

    # Have a conversation
    console.print("[yellow]User:[/yellow] I'm working on a Python project.")
    response1 = chat("I'm working on a Python project.")
    console.print(f"[green]Assistant:[/green] {response1}\n")

    console.print("[yellow]User:[/yellow] What testing framework should I use for it?")
    response2 = chat("What testing framework should I use for it?")
    console.print(f"[green]Assistant:[/green] {response2}\n")

    console.print("[yellow]User:[/yellow] How do I install that?")
    response3 = chat("How do I install that?")
    console.print(f"[green]Assistant:[/green] {response3}\n")

    console.print(f"[cyan]Total messages in history:[/cyan] {len(history)}")


def summarizing_memory():
    """Use conversation summary memory for long conversations"""
    console.print("\n\n[bold cyan]Example 4: Conversation Summary Memory[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # This memory type summarizes old messages to save context
    memory = ConversationSummaryMemory(
        llm=llm,
        return_messages=True,
        max_token_limit=100  # Summarize when exceeding this
    )

    conversation = ConversationChain(
        llm=llm,
        memory=memory,
        verbose=False
    )

    # Simulate a technical discussion
    turns = [
        "I'm building a web application with Flask.",
        "I need to add user authentication.",
        "Should I use JWT tokens or session-based auth?",
        "What about OAuth2?",
    ]

    for turn in turns:
        console.print(f"[yellow]User:[/yellow] {turn}")
        response = conversation.predict(input=turn)
        console.print(f"[green]Assistant:[/green] {response}\n")

    # Show summary
    console.print("[cyan]Memory summary:[/cyan]")
    summary = memory.load_memory_variables({})
    console.print(summary)


def stateful_chatbot():
    """Build a simple stateful chatbot"""
    console.print("\n\n[bold cyan]Example 5: Stateful Chatbot Demo[/bold cyan]\n")

    llm = Ollama(model="llama3.2", temperature=0.7)

    # Create memory with custom key
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    # Create a specialized prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful coding assistant. You remember previous questions "
         "and can refer back to them. Be concise but helpful."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    # Build chain manually
    from langchain_core.runnables import RunnablePassthrough

    def get_history(_):
        return memory.load_memory_variables({})["chat_history"]

    chain = (
        RunnablePassthrough.assign(chat_history=get_history)
        | prompt
        | llm
        | StrOutputParser()
    )

    def chat(user_input: str) -> str:
        """Process a chat message"""
        response = chain.invoke({"input": user_input})

        # Save to memory
        memory.save_context(
            {"input": user_input},
            {"output": response}
        )

        return response

    # Simulate a coding help session
    console.print(Panel(
        "Simulating a coding help session...",
        title="Chatbot Session",
        border_style="blue"
    ))

    messages = [
        "How do I read a file in Python?",
        "What if the file doesn't exist?",
        "Can you show me the complete code with error handling?",
        "Thanks! How do I write to a file instead?",
    ]

    for msg in messages:
        console.print(f"\n[yellow]👤 User:[/yellow] {msg}")
        response = chat(msg)
        console.print(f"[green]🤖 Bot:[/green] {response}")

    console.print(f"\n[cyan]Conversation length:[/cyan] {len(memory.buffer)} exchanges")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 1, Example 04: Conversation Memory[/bold]\n"
        "Learn how to maintain context in multi-turn conversations",
        border_style="blue"
    ))

    try:
        basic_conversation_memory()
        conversation_buffer_window()
        custom_memory_chain()
        summarizing_memory()
        stateful_chatbot()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ All examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Memory allows LLMs to maintain conversation context")
        console.print("  • BufferMemory stores all messages")
        console.print("  • BufferWindowMemory limits history to recent messages")
        console.print("  • SummaryMemory condenses old messages")
        console.print("  • Memory is essential for chatbots and agents")
        console.print("\n[yellow]Next:[/yellow] Run 05_output_parsers.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  1. Ensure Ollama is running")
        console.print("  2. Memory operations may take longer - be patient!")


if __name__ == "__main__":
    main()

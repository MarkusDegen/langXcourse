#!/usr/bin/env python3
"""
Example 05: RAG Chatbot - Complete Document Q&A Application

This example demonstrates:
- Building a complete RAG chatbot
- Multi-turn conversations with context
- Source attribution
- Memory integration

Run: python 05_rag_chatbot.py
"""

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
import os

console = Console()


def setup():
    """Setup local models"""
    Settings.llm = Ollama(model="llama3.2", request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")


def build_knowledge_base():
    """Build the knowledge base from documents"""
    console.print("\n[bold cyan]Building Knowledge Base...[/bold cyan]\n")

    sample_dir = "sample_docs"

    if not os.path.exists(sample_dir):
        console.print(f"[red]Error: {sample_dir} not found[/red]")
        console.print("Please ensure sample documents exist.")
        return None

    # Load documents
    reader = SimpleDirectoryReader(sample_dir)
    documents = reader.load_data()

    console.print(f"[yellow]Loading {len(documents)} documents...[/yellow]")

    # Create index
    index = VectorStoreIndex.from_documents(documents, show_progress=False)

    console.print("[green]✓ Knowledge base ready![/green]")
    console.print(f"[dim]Indexed {len(documents)} documents[/dim]\n")

    return index


def simple_rag_qa():
    """Simple RAG Q&A demonstration"""
    console.print("\n[bold cyan]Example 1: Simple RAG Q&A[/bold cyan]\n")

    index = build_knowledge_base()
    if not index:
        return

    query_engine = index.as_query_engine(similarity_top_k=3)

    # Pre-defined questions
    questions = [
        "What are the types of machine learning?",
        "What products does TechVenture offer?",
        "Tell me about Python functions",
    ]

    for question in questions:
        console.print(f"[yellow]Question:[/yellow] {question}")

        response = query_engine.query(question)

        console.print(Panel(str(response), title="Answer", border_style="green"))

        # Show sources
        console.print("[dim]Sources:[/dim]")
        for node in response.source_nodes:
            filename = node.node.metadata.get('file_name', 'Unknown')
            console.print(f"  • {filename} (score: {node.score:.3f})")
        console.print()


def rag_with_memory():
    """RAG chatbot with conversation memory"""
    console.print("\n\n[bold cyan]Example 2: RAG with Conversation Memory[/bold cyan]\n")

    index = build_knowledge_base()
    if not index:
        return

    # Create chat engine with memory
    memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

    chat_engine = index.as_chat_engine(
        chat_mode="context",
        memory=memory,
        system_prompt=(
            "You are a helpful assistant with access to a knowledge base. "
            "Use the provided context to answer questions accurately. "
            "If you don't know something, say so."
        ),
    )

    # Simulated conversation
    conversation = [
        "What programming languages are mentioned in the documents?",
        "Tell me more about the first one",
        "What are its main features?",
    ]

    console.print("[dim]Simulating a multi-turn conversation...[/dim]\n")

    for i, message in enumerate(conversation, 1):
        console.print(f"[yellow]Turn {i} - User:[/yellow] {message}")

        response = chat_engine.chat(message)

        console.print(f"[green]Assistant:[/green] {response}\n")


def interactive_rag_chatbot():
    """Interactive RAG chatbot"""
    console.print("\n\n[bold cyan]Example 3: Interactive RAG Chatbot[/bold cyan]\n")

    index = build_knowledge_base()
    if not index:
        return

    # Create chat engine
    chat_engine = index.as_chat_engine(
        chat_mode="context",
        system_prompt=(
            "You are a helpful AI assistant with access to a knowledge base about "
            "AI, Python programming, and company information. Answer questions based "
            "on the provided context. Be concise and helpful."
        ),
    )

    console.print(Panel(
        "[bold]Interactive RAG Chatbot[/bold]\n\n"
        "Ask questions about the documents in the knowledge base.\n"
        "Type 'quit' or 'exit' to stop.\n"
        "Type 'sources' to see source attribution.",
        border_style="blue"
    ))

    while True:
        try:
            # Get user input
            user_input = Prompt.ask("\n[cyan]You[/cyan]")

            if user_input.lower() in ['quit', 'exit', 'q']:
                console.print("[yellow]Goodbye![/yellow]")
                break

            if not user_input.strip():
                continue

            # Get response
            response = chat_engine.chat(user_input)

            # Display response
            console.print(f"\n[green]Assistant:[/green] {response}")

            # Show sources if available
            if hasattr(response, 'source_nodes') and response.source_nodes:
                console.print("\n[dim]Sources:[/dim]")
                for node in response.source_nodes[:2]:  # Top 2 sources
                    filename = node.node.metadata.get('file_name', 'Unknown')
                    console.print(f"  • {filename}")

        except KeyboardInterrupt:
            console.print("\n[yellow]Goodbye![/yellow]")
            break
        except Exception as e:
            console.print(f"\n[red]Error:[/red] {e}")


def rag_with_filters():
    """RAG with metadata filtering"""
    console.print("\n\n[bold cyan]Example 4: RAG with Metadata Filtering[/bold cyan]\n")

    # Load with enhanced metadata
    sample_dir = "sample_docs"

    if not os.path.exists(sample_dir):
        return

    reader = SimpleDirectoryReader(
        sample_dir,
        file_metadata=lambda filename: {
            "category": "technical" if any(x in filename.lower() for x in ["ai", "python"]) else "business",
            "filename": filename
        }
    )

    documents = reader.load_data()

    console.print(f"[yellow]Loaded {len(documents)} documents with categories[/yellow]\n")

    # Show categories
    for doc in documents:
        console.print(f"  {doc.metadata['file_name']}: {doc.metadata['category']}")

    console.print()

    # Create index
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()

    question = "What technical topics are covered?"
    console.print(f"[yellow]Question:[/yellow] {question}\n")

    response = query_engine.query(question)
    console.print(Panel(str(response), border_style="green"))


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 2, Example 05: RAG Chatbot[/bold]\n"
        "Complete document Q&A application with RAG",
        border_style="blue"
    ))

    try:
        setup()

        simple_rag_qa()
        rag_with_memory()
        rag_with_filters()

        # Interactive mode
        console.print("\n" + "="*60)
        console.print("[bold]Ready for interactive mode?[/bold]")
        console.print("The chatbot will answer questions about your documents.")
        console.print("="*60)

        proceed = Prompt.ask("\nStart interactive chatbot? (y/n)", default="n")

        if proceed.lower() == 'y':
            interactive_rag_chatbot()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ Module 2 Complete![/bold green]")
        console.print("\n[cyan]Module 2 Key Takeaways:[/cyan]")
        console.print("  • RAG enables LLMs to answer questions from your documents")
        console.print("  • LlamaIndex simplifies RAG implementation")
        console.print("  • Vector indexes enable semantic search")
        console.print("  • Source attribution provides transparency")
        console.print("  • Memory enables context-aware conversations")
        console.print("\n[bold yellow]🎉 RAG Fundamentals completed![/bold yellow]")
        console.print("\n[cyan]Next Module:[/cyan] Vector Databases (Chroma + Superlinked)")
        console.print("  cd ../module_3_vector_databases")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example 03: Query Engines - Advanced Querying

This example demonstrates:
- Different query engine types
- Response modes
- Retrievers
- Source attribution

Run: python 03_query_engine.py
"""

from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from rich.console import Console
from rich.panel import Panel

console = Console()


def setup():
    """Setup local models"""
    Settings.llm = Ollama(model="llama3.2", request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")


def basic_query_engine():
    """Basic query engine usage"""
    console.print("\n[bold cyan]Example 1: Basic Query Engine[/bold cyan]\n")

    docs = [
        Document(text="LlamaIndex is a data framework for LLM applications, especially RAG."),
        Document(text="LangChain provides tools for building LLM-powered applications with chains."),
        Document(text="Vector databases store embeddings for semantic similarity search."),
    ]

    index = VectorStoreIndex.from_documents(docs)
    query_engine = index.as_query_engine()

    question = "What is LlamaIndex?"
    console.print(f"[yellow]Question:[/yellow] {question}\n")

    response = query_engine.query(question)
    console.print(Panel(str(response), title="Response", border_style="green"))


def query_with_sources():
    """Show source attribution"""
    console.print("\n\n[bold cyan]Example 2: Query with Source Attribution[/bold cyan]\n")

    docs = [
        Document(
            text="Python was created by Guido van Rossum in 1991.",
            metadata={"source": "Python History", "year": 1991}
        ),
        Document(
            text="JavaScript was created by Brendan Eich in 1995.",
            metadata={"source": "JS History", "year": 1995}
        ),
        Document(
            text="Rust was initially designed by Graydon Hoare in 2006.",
            metadata={"source": "Rust History", "year": 2006}
        ),
    ]

    index = VectorStoreIndex.from_documents(docs)
    query_engine = index.as_query_engine()

    question = "Who created Python?"
    console.print(f"[yellow]Question:[/yellow] {question}\n")

    response = query_engine.query(question)

    console.print(Panel(str(response), title="Answer", border_style="green"))
    console.print("\n[cyan]Source nodes:[/cyan]")

    for i, node in enumerate(response.source_nodes, 1):
        console.print(f"\n[yellow]Source {i}:[/yellow]")
        console.print(f"  Text: {node.node.text}")
        console.print(f"  Metadata: {node.node.metadata}")
        console.print(f"  Score: {node.score:.4f}")


def custom_response_mode():
    """Different response synthesis modes"""
    console.print("\n\n[bold cyan]Example 3: Response Synthesis Modes[/bold cyan]\n")

    docs = [
        Document(text="RAG retrieves relevant documents from a knowledge base."),
        Document(text="RAG then uses retrieved documents as context for the LLM."),
        Document(text="RAG improves accuracy by grounding responses in real data."),
    ]

    index = VectorStoreIndex.from_documents(docs)

    modes = ["compact", "tree_summarize"]
    question = "How does RAG work?"

    for mode in modes:
        console.print(f"\n[yellow]Response mode: {mode}[/yellow]")
        query_engine = index.as_query_engine(response_mode=mode)
        response = query_engine.query(question)
        console.print(f"[green]{response}[/green]")


def retriever_example():
    """Using retrievers directly"""
    console.print("\n\n[bold cyan]Example 4: Using Retrievers[/bold cyan]\n")

    docs = [
        Document(text="Dogs are loyal pets that love companionship."),
        Document(text="Cats are independent pets that enjoy solitude."),
        Document(text="Birds can be colorful and melodious pets."),
        Document(text="Fish are low-maintenance aquatic pets."),
    ]

    index = VectorStoreIndex.from_documents(docs)

    # Use retriever to get relevant nodes
    retriever = index.as_retriever(similarity_top_k=2)

    query = "Tell me about pets that like people"
    console.print(f"[yellow]Query:[/yellow] {query}\n")

    nodes = retriever.retrieve(query)

    console.print(f"[green]Retrieved {len(nodes)} relevant nodes:[/green]\n")

    for i, node in enumerate(nodes, 1):
        console.print(Panel(
            f"{node.node.text}\n\nScore: {node.score:.4f}",
            title=f"Node {i}",
            border_style="green"
        ))


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 2, Example 03: Query Engines[/bold]\n"
        "Advanced querying techniques",
        border_style="blue"
    ))

    try:
        setup()
        basic_query_engine()
        query_with_sources()
        custom_response_mode()
        retriever_example()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Query engines provide flexible interfaces")
        console.print("  • Source attribution tracks where answers come from")
        console.print("  • Different response modes suit different needs")
        console.print("  • Retrievers can be used independently")
        console.print("\n[yellow]Next:[/yellow] Run 04_document_loaders.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

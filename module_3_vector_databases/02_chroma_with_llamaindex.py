#!/usr/bin/env python3
"""
Example 02: Chroma with LlamaIndex - Integration

This example demonstrates:
- Using Chroma as LlamaIndex vector store
- Building persistent RAG systems
- Loading and updating indexes
- Production patterns

Run: python 02_chroma_with_llamaindex.py
"""

import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, StorageContext, Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from rich.console import Console
from rich.panel import Panel
import os
import shutil

console = Console()


def setup():
    """Setup local models"""
    Settings.llm = Ollama(model="llama3.2", request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")


def basic_integration():
    """Basic Chroma + LlamaIndex integration"""
    console.print("\n[bold cyan]Example 1: Basic Integration[/bold cyan]\n")

    db_path = "./chroma_db_llamaindex"
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    # Create Chroma client and collection
    chroma_client = chromadb.PersistentClient(path=db_path)
    chroma_collection = chroma_client.create_collection("quickstart")

    # Create vector store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # Create storage context
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Create documents
    documents = [
        Document(text="LlamaIndex is a data framework for LLM applications."),
        Document(text="Chroma is a vector database for embeddings."),
        Document(text="RAG combines retrieval with generation."),
    ]

    console.print(f"[yellow]Creating index with Chroma backend...[/yellow]\n")

    # Create index
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context
    )

    console.print("[green]✓ Index created and persisted![/green]\n")

    # Query
    query_engine = index.as_query_engine()
    response = query_engine.query("What is LlamaIndex?")

    console.print(Panel(str(response), title="Response", border_style="green"))


def persistent_rag_system():
    """Build a persistent RAG system"""
    console.print("\n\n[bold cyan]Example 2: Persistent RAG System[/bold cyan]\n")

    db_path = "./rag_chroma_db"
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    # Load documents
    sample_dir = "../module_2_rag_fundamentals/sample_docs"

    if not os.path.exists(sample_dir):
        console.print("[yellow]Sample docs not found, using demo documents[/yellow]\n")
        documents = [
            Document(text="Python is a versatile programming language."),
            Document(text="Machine learning enables computers to learn from data."),
        ]
    else:
        reader = SimpleDirectoryReader(sample_dir)
        documents = reader.load_data()

    console.print(f"[yellow]Building persistent RAG with {len(documents)} documents...[/yellow]\n")

    # Setup Chroma
    chroma_client = chromadb.PersistentClient(path=db_path)
    chroma_collection = chroma_client.create_collection("rag_docs")

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Build index
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=False
    )

    console.print("[green]✓ RAG system built and saved![/green]\n")

    # Query
    query_engine = index.as_query_engine()

    questions = [
        "What programming languages are mentioned?",
        "Tell me about machine learning",
    ]

    for question in questions:
        console.print(f"[yellow]Q:[/yellow] {question}")
        response = query_engine.query(question)
        console.print(f"[green]A:[/green] {response}\n")

    console.print(f"[dim]Database persisted at: {db_path}[/dim]")


def loading_existing_index():
    """Load an existing persisted index"""
    console.print("\n\n[bold cyan]Example 3: Loading Existing Index[/bold cyan]\n")

    db_path = "./rag_chroma_db"

    if not os.path.exists(db_path):
        console.print("[yellow]No existing database found. Run Example 2 first.[/yellow]")
        return

    console.print(f"[yellow]Loading existing index from {db_path}...[/yellow]\n")

    # Load existing database
    chroma_client = chromadb.PersistentClient(path=db_path)
    chroma_collection = chroma_client.get_collection("rag_docs")

    console.print(f"[green]✓ Loaded collection with {chroma_collection.count()} documents[/green]\n")

    # Create vector store and index
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    # Query the loaded index
    query_engine = index.as_query_engine()
    response = query_engine.query("Summarize what you know")

    console.print(Panel(str(response), title="Response from Loaded Index", border_style="green"))


def updating_index():
    """Add documents to existing index"""
    console.print("\n\n[bold cyan]Example 4: Updating Existing Index[/bold cyan]\n")

    db_path = "./updatable_db"
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    # Create initial index
    chroma_client = chromadb.PersistentClient(path=db_path)
    chroma_collection = chroma_client.create_collection("updatable")

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    initial_docs = [
        Document(text="React is a JavaScript library for building UIs."),
        Document(text="Vue.js is a progressive JavaScript framework."),
    ]

    console.print("[yellow]Creating initial index...[/yellow]")
    index = VectorStoreIndex.from_documents(initial_docs, storage_context=storage_context)
    console.print(f"[green]✓ Initial index with {len(initial_docs)} documents[/green]\n")

    # Add more documents
    new_docs = [
        Document(text="Angular is a platform for building web applications."),
        Document(text="Svelte is a compiler for building reactive UIs."),
    ]

    console.print("[yellow]Adding new documents...[/yellow]")
    for doc in new_docs:
        index.insert(doc)

    console.print(f"[green]✓ Added {len(new_docs)} new documents[/green]\n")

    # Query updated index
    query_engine = index.as_query_engine()
    response = query_engine.query("What JavaScript frameworks are available?")

    console.print(Panel(str(response), title="Response from Updated Index", border_style="green"))


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 3, Example 02: Chroma with LlamaIndex[/bold]\n"
        "Building persistent RAG systems",
        border_style="blue"
    ))

    try:
        setup()

        basic_integration()
        persistent_rag_system()
        loading_existing_index()
        updating_index()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Module 3 Complete![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Chroma provides persistent storage for LlamaIndex")
        console.print("  • Indexes can be saved and loaded across sessions")
        console.print("  • Existing indexes can be updated with new documents")
        console.print("  • Production RAG systems need persistence")
        console.print("\n[bold yellow]🎉 Vector Databases completed![/bold yellow]")
        console.print("\n[cyan]Next Module:[/cyan] Simple Agents with LangChain")
        console.print("  cd ../module_4_simple_agents")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example 01: Chroma Basics - Introduction to Vector Databases

This example demonstrates:
- Creating Chroma collections
- Adding and querying documents
- Persistence
- Basic vector operations

Run: python 01_chroma_basics.py
"""

import chromadb
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import os
import shutil

console = Console()


def basic_chroma():
    """Basic Chroma usage"""
    console.print("\n[bold cyan]Example 1: Basic Chroma Operations[/bold cyan]\n")

    # Create in-memory client
    client = chromadb.Client()

    # Create collection
    collection = client.create_collection("demo_collection")

    # Add documents
    documents = [
        "Python is great for data science and machine learning.",
        "JavaScript powers modern web applications.",
        "Rust provides memory safety without garbage collection.",
        "Go is designed for building scalable systems.",
    ]

    ids = [f"doc{i}" for i in range(len(documents))]

    collection.add(
        documents=documents,
        ids=ids
    )

    console.print(f"[green]✓ Added {len(documents)} documents to collection[/green]\n")

    # Query
    query = "What language is good for web development?"
    console.print(f"[yellow]Query:[/yellow] {query}\n")

    results = collection.query(
        query_texts=[query],
        n_results=2
    )

    console.print("[cyan]Top Results:[/cyan]")
    for i, (doc, distance) in enumerate(zip(results['documents'][0], results['distances'][0]), 1):
        console.print(f"{i}. {doc}")
        console.print(f"   Distance: {distance:.4f}\n")


def persistent_chroma():
    """Using persistent storage"""
    console.print("\n[bold cyan]Example 2: Persistent Storage[/bold cyan]\n")

    db_path = "./chroma_db"

    # Clean up if exists (for demo)
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    console.print(f"[yellow]Creating persistent database at {db_path}[/yellow]\n")

    # Create persistent client
    client = chromadb.PersistentClient(path=db_path)

    # Create collection
    collection = client.create_collection("persistent_docs")

    # Add documents
    tech_docs = [
        "Vector databases store high-dimensional embeddings.",
        "Chroma is an open-source embedding database.",
        "Semantic search finds meaning, not just keywords.",
    ]

    collection.add(
        documents=tech_docs,
        ids=[f"tech{i}" for i in range(len(tech_docs))],
        metadatas=[{"topic": "databases"}, {"topic": "tools"}, {"topic": "search"}]
    )

    console.print(f"[green]✓ Saved {len(tech_docs)} documents persistently[/green]")
    console.print(f"[dim]Database persisted to disk at {db_path}[/dim]\n")

    # Verify persistence by creating new client
    new_client = chromadb.PersistentClient(path=db_path)
    loaded_collection = new_client.get_collection("persistent_docs")

    count = loaded_collection.count()
    console.print(f"[green]✓ Loaded collection has {count} documents[/green]")


def metadata_filtering():
    """Using metadata for filtering"""
    console.print("\n\n[bold cyan]Example 3: Metadata Filtering[/bold cyan]\n")

    client = chromadb.Client()
    collection = client.create_collection("books")

    # Add documents with metadata
    books = [
        "The Hobbit is a fantasy novel by J.R.R. Tolkien.",
        "1984 is a dystopian novel by George Orwell.",
        "Dune is a science fiction masterpiece by Frank Herbert.",
        "Foundation is a sci-fi series by Isaac Asimov.",
        "Pride and Prejudice is a classic romance by Jane Austen.",
    ]

    metadata = [
        {"genre": "fantasy", "year": 1937},
        {"genre": "dystopian", "year": 1949},
        {"genre": "sci-fi", "year": 1965},
        {"genre": "sci-fi", "year": 1951},
        {"genre": "romance", "year": 1813},
    ]

    collection.add(
        documents=books,
        ids=[f"book{i}" for i in range(len(books))],
        metadatas=metadata
    )

    console.print(f"[green]Added {len(books)} books[/green]\n")

    # Query with filter
    console.print("[yellow]Query: Science fiction books[/yellow]\n")

    results = collection.query(
        query_texts=["space exploration"],
        n_results=3,
        where={"genre": "sci-fi"}  # Filter by metadata
    )

    table = Table(title="Filtered Results")
    table.add_column("Book", style="cyan")
    table.add_column("Genre", style="yellow")
    table.add_column("Distance", style="green")

    for doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
        table.add_row(doc[:50] + "...", meta['genre'], f"{dist:.4f}")

    console.print(table)


def vector_operations():
    """Understanding vector operations"""
    console.print("\n\n[bold cyan]Example 4: Vector Operations[/bold cyan]\n")

    client = chromadb.Client()

    # Create collection with cosine similarity
    collection = client.create_collection(
        name="vectors",
        metadata={"hnsw:space": "cosine"}  # Use cosine similarity
    )

    docs = [
        "Machine learning models learn from data.",
        "Deep learning uses neural networks with many layers.",
        "Pizza is a popular Italian dish.",
    ]

    collection.add(documents=docs, ids=[f"d{i}" for i in range(len(docs))])

    query = "Tell me about AI"
    results = collection.query(query_texts=[query], n_results=3)

    console.print(f"[yellow]Query:[/yellow] {query}\n")
    console.print("[cyan]Results (sorted by relevance):[/cyan]")

    for i, (doc, dist) in enumerate(zip(results['documents'][0], results['distances'][0]), 1):
        console.print(f"\n{i}. {doc}")
        console.print(f"   Similarity score: {1 - dist:.4f}")  # Convert distance to similarity

    console.print("\n[dim]Note: Lower distance = higher similarity[/dim]")


def batch_operations():
    """Batch adding and querying"""
    console.print("\n\n[bold cyan]Example 5: Batch Operations[/bold cyan]\n")

    client = chromadb.Client()
    collection = client.create_collection("batch_demo")

    # Add large batch
    n_docs = 100
    documents = [f"Document {i} about topic {i % 10}" for i in range(n_docs)]
    ids = [f"id{i}" for i in range(n_docs)]
    metadatas = [{"topic_id": i % 10, "batch": i // 10} for i in range(n_docs)]

    console.print(f"[yellow]Adding {n_docs} documents in batch...[/yellow]")

    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )

    console.print(f"[green]✓ Added {n_docs} documents[/green]\n")

    # Query multiple
    queries = ["topic 3", "topic 7"]
    console.print(f"[yellow]Batch querying for: {queries}[/yellow]\n")

    results = collection.query(
        query_texts=queries,
        n_results=3
    )

    for i, query in enumerate(queries):
        console.print(f"[cyan]Results for '{query}':[/cyan]")
        for doc in results['documents'][i]:
            console.print(f"  • {doc}")
        console.print()


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 3, Example 01: Chroma Basics[/bold]\n"
        "Introduction to vector databases with Chroma",
        border_style="blue"
    ))

    try:
        basic_chroma()
        persistent_chroma()
        metadata_filtering()
        vector_operations()
        batch_operations()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Chroma provides simple vector database operations")
        console.print("  • Persistence saves embeddings across sessions")
        console.print("  • Metadata enables hybrid search")
        console.print("  • Distance metrics measure similarity")
        console.print("  • Batch operations improve efficiency")
        console.print("\n[yellow]Next:[/yellow] Run 02_chroma_with_llamaindex.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

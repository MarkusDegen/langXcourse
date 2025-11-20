#!/usr/bin/env python3
"""
Example 01: Simple Documents - Working with Documents in LlamaIndex

This example demonstrates:
- Creating documents from text
- Document metadata
- Loading from files
- Document inspection

Run: python 01_simple_documents.py
"""

from llama_index.core import Document
from llama_index.core.node_parser import SimpleNodeParser
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import os

console = Console()


def create_simple_document():
    """Create a document from text"""
    console.print("\n[bold cyan]Example 1: Creating Simple Documents[/bold cyan]\n")

    # Create a document
    text = """
    Retrieval Augmented Generation (RAG) is a technique that combines the power of
    large language models with external knowledge retrieval. It works by first
    retrieving relevant information from a knowledge base, then using that
    information to augment the prompt sent to the LLM.
    """

    doc = Document(text=text)

    console.print("[yellow]Document created:[/yellow]")
    console.print(f"[green]Text length:[/green] {len(doc.text)} characters")
    console.print(f"[green]Document ID:[/green] {doc.doc_id}")
    console.print(Panel(doc.text, title="Document Content", border_style="green"))


def document_with_metadata():
    """Add metadata to documents"""
    console.print("\n\n[bold cyan]Example 2: Documents with Metadata[/bold cyan]\n")

    # Create documents with metadata
    docs = [
        Document(
            text="Python is a high-level programming language known for simplicity.",
            metadata={
                "title": "Python Introduction",
                "category": "programming",
                "author": "Tech Writer",
                "difficulty": "beginner"
            }
        ),
        Document(
            text="Machine learning is a subset of AI that learns from data.",
            metadata={
                "title": "ML Basics",
                "category": "AI",
                "author": "Data Scientist",
                "difficulty": "intermediate"
            }
        ),
        Document(
            text="Kubernetes orchestrates containerized applications at scale.",
            metadata={
                "title": "Kubernetes Overview",
                "category": "DevOps",
                "author": "Cloud Engineer",
                "difficulty": "advanced"
            }
        )
    ]

    # Display documents and metadata
    table = Table(title="Documents with Metadata")
    table.add_column("Title", style="cyan")
    table.add_column("Category", style="yellow")
    table.add_column("Difficulty", style="green")
    table.add_column("Preview", style="white")

    for doc in docs:
        table.add_row(
            doc.metadata["title"],
            doc.metadata["category"],
            doc.metadata["difficulty"],
            doc.text[:50] + "..."
        )

    console.print(table)

    console.print("\n[dim]Metadata enables filtering and organization of documents[/dim]")


def load_from_file():
    """Load documents from files"""
    console.print("\n\n[bold cyan]Example 3: Loading from Files[/bold cyan]\n")

    # Check sample docs directory
    sample_dir = "sample_docs"
    if not os.path.exists(sample_dir):
        console.print(f"[red]Error: {sample_dir} directory not found[/red]")
        return

    # Load each file as a document
    documents = []
    for filename in os.listdir(sample_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(sample_dir, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

            doc = Document(
                text=content,
                metadata={
                    "filename": filename,
                    "source": filepath,
                    "file_size": len(content)
                }
            )
            documents.append(doc)

    console.print(f"[green]Loaded {len(documents)} documents[/green]\n")

    # Display summary
    table = Table(title="Loaded Documents")
    table.add_column("Filename", style="cyan")
    table.add_column("Size (chars)", style="yellow")
    table.add_column("Preview", style="white")

    for doc in documents:
        table.add_row(
            doc.metadata["filename"],
            str(doc.metadata["file_size"]),
            doc.text[:60].replace('\n', ' ') + "..."
        )

    console.print(table)


def document_chunking():
    """Demonstrate document chunking into nodes"""
    console.print("\n\n[bold cyan]Example 4: Chunking Documents into Nodes[/bold cyan]\n")

    # Create a longer document
    long_text = """
    Artificial Intelligence has evolved significantly over the past decades.

    Early AI systems were rule-based and could only handle specific tasks. Modern AI,
    particularly with deep learning, can learn patterns from data and generalize to new situations.

    Large Language Models represent a breakthrough in AI. These models are trained on vast
    amounts of text data and can understand and generate human-like text.

    The future of AI includes more efficient models, better reasoning capabilities, and
    integration with other technologies like robotics and quantum computing.
    """

    doc = Document(text=long_text)

    console.print("[yellow]Original document:[/yellow]")
    console.print(f"Length: {len(doc.text)} characters\n")

    # Parse into nodes (chunks)
    parser = SimpleNodeParser.from_defaults(
        chunk_size=100,  # Small chunks for demo
        chunk_overlap=20  # Overlap to maintain context
    )

    nodes = parser.get_nodes_from_documents([doc])

    console.print(f"[green]Split into {len(nodes)} nodes/chunks[/green]\n")

    # Display each chunk
    for i, node in enumerate(nodes, 1):
        console.print(Panel(
            node.get_content(),
            title=f"Node {i} (ID: {node.node_id[:8]}...)",
            border_style="green"
        ))

    console.print("\n[dim]Chunking helps manage context window size and improves retrieval[/dim]")


def document_relationships():
    """Show relationships between documents"""
    console.print("\n\n[bold cyan]Example 5: Document Relationships[/bold cyan]\n")

    # Create related documents
    parent_doc = Document(
        text="This is the main article about Python programming.",
        metadata={"type": "article", "id": "main"}
    )

    child_docs = [
        Document(
            text="Section 1: Python has simple syntax.",
            metadata={"type": "section", "parent": "main", "section": 1}
        ),
        Document(
            text="Section 2: Python has rich libraries.",
            metadata={"type": "section", "parent": "main", "section": 2}
        ),
        Document(
            text="Section 3: Python is used in data science.",
            metadata={"type": "section", "parent": "main", "section": 3}
        )
    ]

    console.print("[yellow]Parent Document:[/yellow]")
    console.print(f"  {parent_doc.text}")
    console.print(f"  Metadata: {parent_doc.metadata}\n")

    console.print("[yellow]Child Documents:[/yellow]")
    for child in child_docs:
        console.print(f"  • {child.text}")
        console.print(f"    Metadata: {child.metadata}")

    console.print("\n[dim]Hierarchical relationships help maintain document structure[/dim]")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 2, Example 01: Simple Documents[/bold]\n"
        "Understanding documents in LlamaIndex",
        border_style="blue"
    ))

    try:
        create_simple_document()
        document_with_metadata()
        load_from_file()
        document_chunking()
        document_relationships()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Documents are the basic unit in LlamaIndex")
        console.print("  • Metadata enables filtering and organization")
        console.print("  • Files can be loaded as documents")
        console.print("  • Chunking splits documents into manageable pieces")
        console.print("  • Relationships maintain document structure")
        console.print("\n[yellow]Next:[/yellow] Run 02_basic_index.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(traceback.format_exc())


if __name__ == "__main__":
    main()

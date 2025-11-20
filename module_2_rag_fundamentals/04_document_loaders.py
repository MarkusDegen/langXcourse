#!/usr/bin/env python3
"""
Example 04: Document Loaders - Loading Various File Types

This example demonstrates:
- Loading text files
- Directory loading
- PDF loading (if available)
- Custom loaders

Run: python 04_document_loaders.py
"""

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, Document
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import os

console = Console()


def setup():
    """Setup local models"""
    Settings.llm = Ollama(model="llama3.2", request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")


def load_directory():
    """Load all documents from a directory"""
    console.print("\n[bold cyan]Example 1: Loading Directory[/bold cyan]\n")

    sample_dir = "sample_docs"

    if not os.path.exists(sample_dir):
        console.print(f"[red]Directory {sample_dir} not found[/red]")
        return None

    console.print(f"[yellow]Loading documents from {sample_dir}/...[/yellow]\n")

    # Load all documents from directory
    reader = SimpleDirectoryReader(sample_dir)
    documents = reader.load_data()

    console.print(f"[green]✓ Loaded {len(documents)} documents[/green]\n")

    # Display document info
    table = Table(title="Loaded Documents")
    table.add_column("Filename", style="cyan")
    table.add_column("Size", style="yellow")
    table.add_column("Preview", style="white")

    for doc in documents:
        filename = doc.metadata.get('file_name', 'Unknown')
        size = len(doc.text)
        preview = doc.text[:80].replace('\n', ' ') + "..."

        table.add_row(filename, f"{size} chars", preview)

    console.print(table)

    return documents


def query_loaded_documents(documents):
    """Query the loaded documents"""
    console.print("\n\n[bold cyan]Example 2: Querying Loaded Documents[/bold cyan]\n")

    if not documents:
        console.print("[red]No documents to query[/red]")
        return

    console.print("[yellow]Creating index from documents...[/yellow]\n")

    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()

    # Ask questions about different documents
    questions = [
        "What are the main types of machine learning?",
        "Tell me about Python data types",
        "What products does the company offer?",
    ]

    for question in questions:
        console.print(f"[yellow]Q:[/yellow] {question}")
        response = query_engine.query(question)
        console.print(Panel(str(response), border_style="green"))
        console.print()


def load_with_metadata():
    """Load documents with custom metadata"""
    console.print("\n[bold cyan]Example 3: Loading with Custom Metadata[/bold cyan]\n")

    sample_dir = "sample_docs"

    if not os.path.exists(sample_dir):
        console.print("[red]Directory not found[/red]")
        return

    # Load with metadata
    reader = SimpleDirectoryReader(
        sample_dir,
        file_metadata=lambda filename: {
            "category": "technical" if "guide" in filename.lower() or "ai" in filename.lower() else "business",
            "source_dir": sample_dir
        }
    )

    documents = reader.load_data()

    console.print(f"[green]Loaded {len(documents)} documents with metadata[/green]\n")

    for doc in documents:
        console.print(f"[cyan]{doc.metadata.get('file_name')}:[/cyan]")
        console.print(f"  Category: {doc.metadata.get('category')}")
        console.print(f"  Source: {doc.metadata.get('source_dir')}\n")


def recursive_directory_load():
    """Load documents recursively"""
    console.print("\n\n[bold cyan]Example 4: Recursive Directory Loading[/bold cyan]\n")

    # For demonstration, we'll scan current directory
    current_dir = "."

    console.print(f"[yellow]Scanning {current_dir} recursively for .txt and .md files...[/yellow]\n")

    try:
        reader = SimpleDirectoryReader(
            current_dir,
            recursive=True,
            required_exts=[".txt", ".md"],
            exclude_hidden=True
        )

        documents = reader.load_data()

        console.print(f"[green]Found {len(documents)} documents[/green]\n")

        # Show first few
        for i, doc in enumerate(documents[:3], 1):
            filename = doc.metadata.get('file_path', 'Unknown')
            console.print(f"{i}. {filename} ({len(doc.text)} chars)")

        if len(documents) > 3:
            console.print(f"... and {len(documents) - 3} more")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


def custom_document_creation():
    """Create documents programmatically"""
    console.print("\n\n[bold cyan]Example 5: Programmatic Document Creation[/bold cyan]\n")

    # Create documents from various sources
    documents = []

    # From strings
    code_examples = {
        "Python": "print('Hello World')",
        "JavaScript": "console.log('Hello World');",
        "Rust": "println!(\"Hello World\");",
    }

    for lang, code in code_examples.items():
        doc = Document(
            text=f"{lang} example: {code}",
            metadata={
                "type": "code_example",
                "language": lang,
                "category": "hello_world"
            }
        )
        documents.append(doc)

    console.print(f"[green]Created {len(documents)} documents programmatically[/green]\n")

    # Create index and query
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()

    question = "Show me a JavaScript example"
    console.print(f"[yellow]Question:[/yellow] {question}\n")

    response = query_engine.query(question)
    console.print(Panel(str(response), border_style="green"))


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 2, Example 04: Document Loaders[/bold]\n"
        "Loading documents from various sources",
        border_style="blue"
    ))

    try:
        setup()

        documents = load_directory()
        query_loaded_documents(documents)
        load_with_metadata()
        recursive_directory_load()
        custom_document_creation()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • SimpleDirectoryReader loads entire directories")
        console.print("  • Metadata can be added during loading")
        console.print("  • Recursive loading handles nested directories")
        console.print("  • Documents can be created programmatically")
        console.print("  • Different file types can be filtered")
        console.print("\n[yellow]Next:[/yellow] Run 05_rag_chatbot.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

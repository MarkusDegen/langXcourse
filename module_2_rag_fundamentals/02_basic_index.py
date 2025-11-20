#!/usr/bin/env python3
"""
Example 02: Basic Index - Creating Vector Indexes

This example demonstrates:
- Building a vector store index
- Using local embeddings
- Simple querying
- Understanding vector similarity

Run: python 02_basic_index.py
"""

from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from rich.console import Console
from rich.panel import Panel

console = Console()


def setup_local_models():
    """Configure LlamaIndex to use local models"""
    console.print("\n[bold cyan]Setting up local models...[/bold cyan]")

    # Configure local LLM
    Settings.llm = Ollama(model="llama3.2", request_timeout=120.0)

    # Configure local embeddings
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

    console.print("[green]✓ Local models configured[/green]")
    console.print("  LLM: llama3.2")
    console.print("  Embeddings: nomic-embed-text\n")


def create_basic_index():
    """Create a simple vector index"""
    console.print("\n[bold cyan]Example 1: Creating Basic Vector Index[/bold cyan]\n")

    # Create sample documents
    documents = [
        Document(text="Python is a programming language known for its simplicity and readability."),
        Document(text="JavaScript is commonly used for web development and runs in browsers."),
        Document(text="Rust is a systems programming language focused on safety and performance."),
        Document(text="SQL is used for managing and querying relational databases."),
        Document(text="TypeScript adds static typing to JavaScript for better tooling."),
    ]

    console.print(f"[yellow]Creating index from {len(documents)} documents...[/yellow]")

    # Build index
    index = VectorStoreIndex.from_documents(documents)

    console.print("[green]✓ Index created successfully![/green]\n")

    # Query the index
    query_engine = index.as_query_engine()

    questions = [
        "What language is good for web development?",
        "Which language focuses on safety?",
        "Tell me about Python"
    ]

    for question in questions:
        console.print(f"[yellow]Question:[/yellow] {question}")
        response = query_engine.query(question)
        console.print(Panel(str(response), border_style="green"))
        console.print()


def index_with_metadata():
    """Create index with metadata filtering"""
    console.print("\n[bold cyan]Example 2: Index with Metadata[/bold cyan]\n")

    # Documents with rich metadata
    documents = [
        Document(
            text="Machine learning uses algorithms to learn patterns from data without explicit programming.",
            metadata={"topic": "AI", "difficulty": "intermediate", "category": "fundamentals"}
        ),
        Document(
            text="Neural networks are inspired by biological brains and consist of interconnected nodes.",
            metadata={"topic": "AI", "difficulty": "intermediate", "category": "deep_learning"}
        ),
        Document(
            text="Supervised learning trains models on labeled data with known outputs.",
            metadata={"topic": "AI", "difficulty": "beginner", "category": "fundamentals"}
        ),
        Document(
            text="Transformers revolutionized NLP with attention mechanisms for processing sequences.",
            metadata={"topic": "AI", "difficulty": "advanced", "category": "deep_learning"}
        ),
    ]

    console.print(f"[yellow]Creating index with metadata...[/yellow]\n")

    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()

    # Query
    question = "What is supervised learning?"
    console.print(f"[yellow]Question:[/yellow] {question}")

    response = query_engine.query(question)
    console.print(Panel(str(response), border_style="green"))


def understanding_embeddings():
    """Show how embeddings work"""
    console.print("\n\n[bold cyan]Example 3: Understanding Embeddings[/bold cyan]\n")

    # Get embedding model
    embed_model = OllamaEmbedding(model_name="nomic-embed-text")

    # Create embeddings for similar and different texts
    texts = [
        "The cat sat on the mat",
        "A feline rested on a rug",  # Similar meaning
        "Python is a programming language",  # Different meaning
    ]

    console.print("[yellow]Generating embeddings for texts...[/yellow]\n")

    embeddings = []
    for text in texts:
        embedding = embed_model.get_text_embedding(text)
        embeddings.append(embedding)
        console.print(f"Text: {text}")
        console.print(f"Embedding dimension: {len(embedding)}")
        console.print(f"First 5 values: {embedding[:5]}\n")

    # Calculate similarity (cosine similarity)
    import numpy as np

    def cosine_similarity(vec1, vec2):
        """Calculate cosine similarity between two vectors"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    console.print("[cyan]Similarity scores (0=different, 1=identical):[/cyan]")
    sim_1_2 = cosine_similarity(embeddings[0], embeddings[1])
    sim_1_3 = cosine_similarity(embeddings[0], embeddings[2])

    console.print(f"  '{texts[0]}' vs '{texts[1]}': {sim_1_2:.4f}")
    console.print(f"  '{texts[0]}' vs '{texts[2]}': {sim_1_3:.4f}")

    console.print("\n[dim]Similar meanings have higher similarity scores![/dim]")


def query_with_similarity_threshold():
    """Query with similarity filtering"""
    console.print("\n\n[bold cyan]Example 4: Similarity Threshold[/bold cyan]\n")

    # Create documents about different topics
    documents = [
        Document(text="Paris is the capital of France and known for the Eiffel Tower."),
        Document(text="Tokyo is Japan's capital, famous for technology and culture."),
        Document(text="Pizza originated in Italy and is now popular worldwide."),
        Document(text="Sushi is traditional Japanese cuisine made with rice and seafood."),
        Document(text="The Louvre museum in Paris houses thousands of artworks."),
    ]

    console.print("[yellow]Creating index...[/yellow]\n")

    index = VectorStoreIndex.from_documents(documents)

    # Query with different parameters
    query_engine = index.as_query_engine(similarity_top_k=2)  # Return top 2 matches

    question = "Tell me about Japanese food"
    console.print(f"[yellow]Question:[/yellow] {question}")
    console.print(f"[yellow]Retrieving top 2 similar documents...[/yellow]\n")

    response = query_engine.query(question)
    console.print(Panel(str(response), border_style="green"))


def streaming_query():
    """Demonstrate streaming responses"""
    console.print("\n\n[bold cyan]Example 5: Streaming Query Responses[/bold cyan]\n")

    documents = [
        Document(
            text="Quantum computing uses quantum mechanical phenomena like superposition and "
                 "entanglement to perform computations. Unlike classical bits which are either 0 or 1, "
                 "quantum bits (qubits) can exist in multiple states simultaneously."
        ),
        Document(
            text="Classical computers use binary bits for computation. Each bit represents either "
                 "a 0 or 1. Modern CPUs can process billions of operations per second using "
                 "transistor-based logic gates."
        ),
    ]

    console.print("[yellow]Creating index...[/yellow]\n")

    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine(streaming=True)

    question = "Explain quantum computing"
    console.print(f"[yellow]Question:[/yellow] {question}\n")
    console.print("[green]Response (streaming):[/green] ", end="")

    response = query_engine.query(question)

    # Stream the response
    for text in response.response_gen:
        console.print(text, end="")

    console.print("\n")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 2, Example 02: Basic Index[/bold]\n"
        "Building and querying vector indexes",
        border_style="blue"
    ))

    try:
        # Setup
        setup_local_models()

        # Run examples
        create_basic_index()
        index_with_metadata()
        understanding_embeddings()
        query_with_similarity_threshold()
        streaming_query()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ Examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Vector indexes enable semantic search")
        console.print("  • Embeddings convert text to numerical vectors")
        console.print("  • Similar meanings have similar embeddings")
        console.print("  • Local models work completely offline")
        console.print("  • Metadata enables filtering and organization")
        console.print("\n[yellow]Next:[/yellow] Run 03_query_engine.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  1. Ensure Ollama is running")
        console.print("  2. Pull required models:")
        console.print("     ollama pull llama3.2")
        console.print("     ollama pull nomic-embed-text")
        import traceback
        console.print(f"\n[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

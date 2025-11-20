#!/usr/bin/env python3
"""
Setup Verification Script
Checks that all required components are installed and working.
"""

import sys
import platform
from rich.console import Console
from rich.table import Table

console = Console()


def check_python_version():
    """Check Python version is 3.10+"""
    version = sys.version_info
    if version.major == 3 and version.minor >= 10:
        return True, f"{version.major}.{version.minor}.{version.micro}"
    return False, f"{version.major}.{version.minor}.{version.micro}"


def check_module(module_name, import_name=None):
    """Check if a Python module is installed"""
    if import_name is None:
        import_name = module_name

    try:
        __import__(import_name)
        return True, "✓ Installed"
    except ImportError:
        return False, "✗ Not found"


def check_ollama():
    """Check if Ollama is installed and running"""
    try:
        import ollama
        # Try to list models
        client = ollama.Client()
        models = client.list()
        model_names = [m['name'] for m in models.get('models', [])]

        if model_names:
            return True, f"✓ Running ({len(model_names)} models)"
        else:
            return False, "✓ Installed but no models pulled"
    except Exception as e:
        return False, f"✗ Not available: {str(e)[:50]}"


def main():
    console.print("\n[bold blue]🔍 Agentic AI Course - Setup Verification[/bold blue]\n")

    # System info
    console.print(f"[cyan]Platform:[/cyan] {platform.system()} {platform.release()}")
    console.print(f"[cyan]Architecture:[/cyan] {platform.machine()}\n")

    # Python version
    py_ok, py_version = check_python_version()
    if py_ok:
        console.print(f"[green]✓[/green] Python version: {py_version}")
    else:
        console.print(f"[red]✗[/red] Python version: {py_version} (need 3.10+)")

    # Create requirements table
    table = Table(title="\nPython Packages", show_header=True)
    table.add_column("Package", style="cyan")
    table.add_column("Status", style="white")

    packages = [
        ("langchain", "langchain"),
        ("langchain-community", "langchain_community"),
        ("langchain-core", "langchain_core"),
        ("llama-index", "llama_index"),
        ("langgraph", "langgraph"),
        ("chromadb", "chromadb"),
        ("superlinked", "superlinked"),
        ("sentence-transformers", "sentence_transformers"),
        ("ollama", "ollama"),
        ("pypdf", "pypdf"),
        ("python-docx", "docx"),
        ("beautifulsoup4", "bs4"),
        ("python-dotenv", "dotenv"),
        ("tiktoken", "tiktoken"),
        ("rich", "rich"),
    ]

    all_ok = True
    for pkg_name, import_name in packages:
        ok, status = check_module(pkg_name, import_name)
        if not ok:
            all_ok = False
            table.add_row(pkg_name, f"[red]{status}[/red]")
        else:
            table.add_row(pkg_name, f"[green]{status}[/green]")

    console.print(table)

    # Check Ollama
    console.print("\n[bold]Ollama Status:[/bold]")
    ollama_ok, ollama_status = check_ollama()
    if ollama_ok:
        console.print(f"[green]{ollama_status}[/green]")
    else:
        console.print(f"[yellow]{ollama_status}[/yellow]")
        console.print("\n[yellow]To install Ollama:[/yellow]")
        console.print("  Linux: curl -fsSL https://ollama.com/install.sh | sh")
        console.print("  Windows: Download from https://ollama.com/download")
        console.print("\n[yellow]After installation, pull a model:[/yellow]")
        console.print("  ollama pull llama3.2")
        console.print("  ollama pull nomic-embed-text")

    # Final summary
    console.print("\n" + "="*60)
    if all_ok and ollama_ok:
        console.print("[bold green]✓ All checks passed! You're ready to start the course.[/bold green]")
        console.print("\n[cyan]Next step:[/cyan] cd module_1_basics && python 01_hello_llm.py")
    else:
        console.print("[bold yellow]⚠ Some components are missing.[/bold yellow]")
        if not all_ok:
            console.print("\nInstall missing packages:")
            console.print("  [cyan]pip install -r requirements.txt[/cyan]")
        console.print("\n[cyan]Then run this script again to verify.[/cyan]")
    console.print("="*60 + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example 05: Output Parsers - Structuring LLM Responses

This example demonstrates:
- String output parsers
- JSON output parsers
- Pydantic output parsers
- List and comma-separated parsers
- Custom output parsers

Run: python 05_output_parsers.py
"""

from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    CommaSeparatedListOutputParser,
)
from langchain_core.pydantic_v1 import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.json import JSON
import json

console = Console()


def string_parser():
    """Basic string output parser"""
    console.print("\n[bold cyan]Example 1: String Output Parser[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    prompt = ChatPromptTemplate.from_template(
        "Write a one-sentence summary of: {topic}"
    )

    # String parser (default)
    chain = prompt | llm | StrOutputParser()

    topic = "machine learning"
    console.print(f"[yellow]Topic:[/yellow] {topic}\n")

    response = chain.invoke({"topic": topic})

    console.print(f"[green]Response type:[/green] {type(response)}")
    console.print(f"[green]Response:[/green] {response}")


def list_parser():
    """Parse comma-separated lists"""
    console.print("\n\n[bold cyan]Example 2: Comma-Separated List Parser[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Create parser
    parser = CommaSeparatedListOutputParser()

    prompt = ChatPromptTemplate.from_template(
        "List 5 {category}. Return only the items separated by commas, nothing else.\n"
        "{format_instructions}"
    )

    # Add format instructions to prompt
    chain = prompt | llm | parser

    category = "programming languages"
    console.print(f"[yellow]Category:[/yellow] {category}\n")

    response = chain.invoke({
        "category": category,
        "format_instructions": parser.get_format_instructions()
    })

    console.print(f"[green]Response type:[/green] {type(response)}")
    console.print(f"[green]Parsed list:[/green]")
    for i, item in enumerate(response, 1):
        console.print(f"  {i}. {item.strip()}")


def json_parser():
    """Parse JSON output"""
    console.print("\n\n[bold cyan]Example 3: JSON Output Parser[/bold cyan]\n")

    llm = Ollama(model="llama3.2", temperature=0.1)

    # Create JSON parser
    parser = JsonOutputParser()

    prompt = ChatPromptTemplate.from_template(
        "Provide information about {topic} in the following JSON format:\n"
        "{format_instructions}\n\n"
        "Include: name, category, description (brief), year_invented\n"
        "Return ONLY valid JSON, no other text."
    )

    chain = prompt | llm | parser

    topic = "Python programming language"
    console.print(f"[yellow]Topic:[/yellow] {topic}\n")

    try:
        response = chain.invoke({
            "topic": topic,
            "format_instructions": parser.get_format_instructions()
        })

        console.print("[green]Parsed JSON:[/green]")
        console.print(JSON(json.dumps(response, indent=2)))
        console.print(f"\n[green]Response type:[/green] {type(response)}")

    except Exception as e:
        console.print(f"[red]Parsing error:[/red] {e}")
        console.print("[dim]Note: JSON parsing can be tricky with LLMs. May need retries.[/dim]")


def pydantic_parser():
    """Use Pydantic models for structured output"""
    console.print("\n\n[bold cyan]Example 4: Pydantic Output Parser[/bold cyan]\n")

    # Define the structure we want
    class Book(BaseModel):
        """Information about a book"""
        title: str = Field(description="The title of the book")
        author: str = Field(description="The author's name")
        genre: str = Field(description="The book's genre")
        year: int = Field(description="Publication year")

    llm = Ollama(model="llama3.2", temperature=0.1)

    # Create parser from Pydantic model
    parser = JsonOutputParser(pydantic_object=Book)

    prompt = ChatPromptTemplate.from_template(
        "Provide information about the book '{book_name}' in this JSON format:\n"
        "{format_instructions}\n\n"
        "Return ONLY valid JSON."
    )

    chain = prompt | llm | parser

    book_name = "1984"
    console.print(f"[yellow]Book:[/yellow] {book_name}\n")

    try:
        response = chain.invoke({
            "book_name": book_name,
            "format_instructions": parser.get_format_instructions()
        })

        console.print("[green]Parsed book information:[/green]")
        console.print(JSON(json.dumps(response, indent=2)))

        # Access fields directly
        console.print(f"\n[cyan]Title:[/cyan] {response['title']}")
        console.print(f"[cyan]Author:[/cyan] {response['author']}")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")


def custom_parser():
    """Create a custom output parser"""
    console.print("\n\n[bold cyan]Example 5: Custom Output Parser[/bold cyan]\n")

    from langchain_core.output_parsers import BaseOutputParser
    from typing import List

    class BulletPointParser(BaseOutputParser[List[str]]):
        """Custom parser that extracts bullet points"""

        def parse(self, text: str) -> List[str]:
            """Parse bullet points from text"""
            lines = text.strip().split('\n')
            bullets = []

            for line in lines:
                line = line.strip()
                # Extract lines that start with -, *, or •
                if line.startswith(('-', '*', '•')):
                    # Remove the bullet character and whitespace
                    cleaned = line.lstrip('-*• ').strip()
                    if cleaned:
                        bullets.append(cleaned)

            return bullets

    llm = Ollama(model="llama3.2")
    parser = BulletPointParser()

    prompt = ChatPromptTemplate.from_template(
        "List the key benefits of {topic} as bullet points. "
        "Use - or * for bullets. Provide 4-5 points."
    )

    chain = prompt | llm | parser

    topic = "using local LLMs"
    console.print(f"[yellow]Topic:[/yellow] {topic}\n")

    response = chain.invoke({"topic": topic})

    console.print(f"[green]Response type:[/green] {type(response)}")
    console.print("[green]Parsed bullet points:[/green]")
    for i, point in enumerate(response, 1):
        console.print(f"  {i}. {point}")


def multi_field_extraction():
    """Extract multiple structured fields"""
    console.print("\n\n[bold cyan]Example 6: Multi-Field Extraction[/bold cyan]\n")

    class TechConcept(BaseModel):
        """Structured information about a technology concept"""
        name: str = Field(description="Name of the concept")
        definition: str = Field(description="Brief definition")
        use_cases: List[str] = Field(description="List of 2-3 use cases")
        pros: List[str] = Field(description="2-3 advantages")
        cons: List[str] = Field(description="2-3 disadvantages")

    llm = Ollama(model="llama3.2", temperature=0.1)
    parser = JsonOutputParser(pydantic_object=TechConcept)

    prompt = ChatPromptTemplate.from_template(
        "Provide structured information about {concept}:\n"
        "{format_instructions}\n\n"
        "Return ONLY valid JSON, be concise."
    )

    chain = prompt | llm | parser

    concept = "microservices architecture"
    console.print(f"[yellow]Concept:[/yellow] {concept}\n")

    try:
        response = chain.invoke({
            "concept": concept,
            "format_instructions": parser.get_format_instructions()
        })

        console.print(Panel(
            JSON(json.dumps(response, indent=2)),
            title="Structured Output",
            border_style="green"
        ))

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        console.print("[dim]Tip: Structured output works best with temperature=0.1[/dim]")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 1, Example 05: Output Parsers[/bold]\n"
        "Structure LLM outputs for downstream use",
        border_style="blue"
    ))

    try:
        string_parser()
        list_parser()
        json_parser()
        pydantic_parser()
        custom_parser()
        multi_field_extraction()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ Module 1 Complete![/bold green]")
        console.print("\n[cyan]Module 1 Key Takeaways:[/cyan]")
        console.print("  • Local LLMs run without external APIs")
        console.print("  • LangChain provides powerful abstractions")
        console.print("  • Templates make prompts reusable")
        console.print("  • Memory enables contextual conversations")
        console.print("  • Parsers structure outputs for code integration")
        console.print("\n[bold yellow]🎉 Module 1 completed successfully![/bold yellow]")
        console.print("\n[cyan]Next Module:[/cyan] RAG Fundamentals with LlamaIndex")
        console.print("  cd ../module_2_rag_fundamentals")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  1. Use lower temperature (0.1) for structured output")
        console.print("  2. JSON parsing may require multiple attempts")
        console.print("  3. Some parsers work better with specific prompts")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example 03: Prompt Templates - Reusable Prompt Patterns

This example demonstrates:
- Creating and using prompt templates
- Few-shot prompting
- System messages and roles
- Prompt composition

Run: python 03_prompt_templates.py
"""

from langchain_community.llms import Ollama
from langchain_core.prompts import (
    ChatPromptTemplate,
    PromptTemplate,
    FewShotPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_core.output_parsers import StrOutputParser
from rich.console import Console
from rich.panel import Panel

console = Console()


def basic_template():
    """Basic prompt template usage"""
    console.print("\n[bold cyan]Example 1: Basic Prompt Template[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Create a simple template
    template = "Tell me a {adjective} fact about {topic}."
    prompt = PromptTemplate(
        template=template,
        input_variables=["adjective", "topic"]
    )

    chain = prompt | llm | StrOutputParser()

    # Use it multiple times with different inputs
    examples = [
        {"adjective": "surprising", "topic": "octopuses"},
        {"adjective": "interesting", "topic": "quantum physics"},
        {"adjective": "fun", "topic": "ancient Rome"},
    ]

    for ex in examples:
        console.print(f"[yellow]Input:[/yellow] {ex}")
        response = chain.invoke(ex)
        console.print(f"[green]Response:[/green] {response}\n")


def system_and_user_messages():
    """Using system and user message templates"""
    console.print("\n[bold cyan]Example 2: System and User Messages[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Create a prompt with system and user messages
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a {role}. You always respond in a {style} manner."),
        ("human", "{question}"),
    ])

    chain = prompt | llm | StrOutputParser()

    # Try different personas
    console.print("[yellow]Persona 1: Pirate poet[/yellow]")
    response1 = chain.invoke({
        "role": "pirate poet",
        "style": "rhyming and swashbuckling",
        "question": "What is artificial intelligence?"
    })
    console.print(Panel(response1, border_style="green"))

    console.print("\n[yellow]Persona 2: Professional scientist[/yellow]")
    response2 = chain.invoke({
        "role": "professional scientist",
        "style": "precise and technical",
        "question": "What is artificial intelligence?"
    })
    console.print(Panel(response2, border_style="green"))


def few_shot_prompting():
    """Few-shot learning with examples"""
    console.print("\n\n[bold cyan]Example 3: Few-Shot Prompting[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Define examples for the model to learn from
    examples = [
        {
            "input": "happy",
            "output": "joyful, delighted, cheerful"
        },
        {
            "input": "fast",
            "output": "quick, speedy, rapid"
        },
        {
            "input": "smart",
            "output": "intelligent, clever, bright"
        },
    ]

    # Create a formatter for examples
    example_prompt = PromptTemplate(
        input_variables=["input", "output"],
        template="Word: {input}\nSynonyms: {output}"
    )

    # Create the few-shot prompt
    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="Give three synonyms for each word, separated by commas.\n\n",
        suffix="\nWord: {input}\nSynonyms:",
        input_variables=["input"]
    )

    chain = few_shot_prompt | llm | StrOutputParser()

    # Test with new words
    test_words = ["brave", "cold", "big"]

    for word in test_words:
        console.print(f"[yellow]Word:[/yellow] {word}")
        response = chain.invoke({"input": word})
        console.print(f"[green]Synonyms:[/green] {response}\n")


def prompt_composition():
    """Compose complex prompts from parts"""
    console.print("\n[bold cyan]Example 4: Prompt Composition[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    # Define reusable components
    system_template = SystemMessagePromptTemplate.from_template(
        "You are an expert in {domain}. You provide {length} answers."
    )

    human_template = HumanMessagePromptTemplate.from_template(
        "Question: {question}\n\nProvide your answer with {detail_level} detail."
    )

    # Compose them
    chat_prompt = ChatPromptTemplate.from_messages([
        system_template,
        human_template
    ])

    chain = chat_prompt | llm | StrOutputParser()

    # Use with different configurations
    configs = [
        {
            "domain": "computer science",
            "length": "concise",
            "question": "What is recursion?",
            "detail_level": "minimal"
        },
        {
            "domain": "biology",
            "length": "detailed",
            "question": "How does photosynthesis work?",
            "detail_level": "comprehensive"
        },
    ]

    for config in configs:
        console.print(f"[yellow]Domain:[/yellow] {config['domain']}")
        console.print(f"[yellow]Question:[/yellow] {config['question']}\n")

        response = chain.invoke(config)
        console.print(Panel(response, border_style="green"))
        console.print()


def conditional_prompting():
    """Demonstrate conditional logic in prompts"""
    console.print("\n[bold cyan]Example 5: Conditional Prompting[/bold cyan]\n")

    llm = Ollama(model="llama3.2")

    def create_prompt_for_age(age: int) -> str:
        """Create appropriate prompt based on age"""
        if age < 10:
            style = "very simple terms suitable for a young child"
        elif age < 18:
            style = "clear terms suitable for a teenager"
        else:
            style = "technical detail suitable for an adult"

        return f"Explain {{concept}} using {style}. Keep it to 2 sentences."

    # Test with different ages
    test_cases = [
        {"age": 8, "concept": "gravity"},
        {"age": 15, "concept": "gravity"},
        {"age": 30, "concept": "gravity"},
    ]

    for case in test_cases:
        template = create_prompt_for_age(case["age"])
        prompt = PromptTemplate(template=template, input_variables=["concept"])
        chain = prompt | llm | StrOutputParser()

        console.print(f"[yellow]Age:[/yellow] {case['age']}")
        console.print(f"[yellow]Concept:[/yellow] {case['concept']}\n")

        response = chain.invoke({"concept": case["concept"]})
        console.print(f"[green]Response:[/green] {response}\n")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 1, Example 03: Prompt Templates[/bold]\n"
        "Master the art of reusable and composable prompts",
        border_style="blue"
    ))

    try:
        basic_template()
        system_and_user_messages()
        few_shot_prompting()
        prompt_composition()
        conditional_prompting()

        # Summary
        console.print("\n" + "="*60)
        console.print("[bold green]✓ All examples completed![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Templates make prompts reusable and maintainable")
        console.print("  • System messages set behavior, user messages ask questions")
        console.print("  • Few-shot examples teach the model patterns")
        console.print("  • Prompts can be composed from modular parts")
        console.print("  • Conditional logic can create adaptive prompts")
        console.print("\n[yellow]Next:[/yellow] Run 04_conversation_memory.py")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        console.print("\n[yellow]Troubleshooting:[/yellow]")
        console.print("  1. Ensure Ollama is running")
        console.print("  2. Check model availability: ollama list")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example 02: RAG Agent - Combining Agents with RAG

This example demonstrates:
- Creating document query tools
- Integrating RAG with agents
- Multi-tool agent systems
- Practical agent applications

Run: python 02_rag_agent.py
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.llms import Ollama
from langchain.tools import Tool, tool
from langchain_core.prompts import PromptTemplate
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama as LlamaOllama
from rich.console import Console
from rich.panel import Panel

console = Console()


def setup_llamaindex():
    """Setup LlamaIndex with local models"""
    Settings.llm = LlamaOllama(model="llama3.2", request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")


def create_knowledge_base():
    """Create a simple knowledge base"""
    documents = [
        Document(text="Python is a high-level programming language created by Guido van Rossum. It emphasizes code readability and simplicity."),
        Document(text="Machine learning is a subset of AI that enables systems to learn from data without explicit programming."),
        Document(text="RAG (Retrieval Augmented Generation) combines information retrieval with text generation to provide accurate, grounded responses."),
        Document(text="LangChain is a framework for developing applications powered by language models, providing tools for chains, agents, and memory."),
        Document(text="Vector databases store embeddings and enable semantic search based on similarity rather than exact matches."),
    ]

    index = VectorStoreIndex.from_documents(documents)
    return index.as_query_engine()


def rag_agent_example():
    """Create an agent with RAG capabilities"""
    console.print("\n[bold cyan]Example 1: Agent with RAG Tool[/bold cyan]\n")

    # Setup
    setup_llamaindex()
    llm = Ollama(model="llama3.2", temperature=0)

    # Create knowledge base
    console.print("[yellow]Creating knowledge base...[/yellow]")
    query_engine = create_knowledge_base()
    console.print("[green]✓ Knowledge base ready[/green]\n")

    # Create RAG tool
    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the knowledge base for information about Python, ML, RAG, LangChain, and vector databases.
        Use this when the question is about technical topics."""
        try:
            response = query_engine.query(query)
            return str(response)
        except Exception as e:
            return f"Error querying knowledge base: {e}"

    # Create calculator tool
    @tool
    def calculator(expression: str) -> str:
        """Perform mathematical calculations. Input should be a valid math expression."""
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except Exception as e:
            return f"Error: {e}"

    tools = [search_knowledge_base, calculator]

    # Create prompt
    prompt = PromptTemplate.from_template(
        """You are a helpful AI assistant with access to tools. Answer questions by using the appropriate tools.

Tools available:
{tools}

Use this format:
Question: {input}
Thought: think about which tool to use
Action: [{tool_names}]
Action Input: input for the tool
Observation: result from tool
... (repeat as needed) ...
Thought: I can now answer
Final Answer: your complete answer

Question: {input}
{agent_scratchpad}"""
    )

    # Create agent
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )

    # Test questions
    questions = [
        "What is RAG?",
        "What is 144 divided by 12?",
        "Tell me about Python and then calculate 5 * 20",
    ]

    for question in questions:
        console.print(f"\n[yellow]Question:[/yellow] {question}\n")

        try:
            result = agent_executor.invoke({"input": question})
            console.print(Panel(result['output'], title="Answer", border_style="green"))
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")

        console.print("\n" + "-"*60)


def specialized_agent():
    """Create a specialized technical assistant agent"""
    console.print("\n\n[bold cyan]Example 2: Specialized Technical Assistant[/bold cyan]\n")

    setup_llamaindex()
    llm = Ollama(model="llama3.2", temperature=0)

    # Create domain-specific knowledge base
    tech_docs = [
        Document(text="API stands for Application Programming Interface. It's a set of protocols for building software applications."),
        Document(text="REST APIs use HTTP methods: GET (retrieve), POST (create), PUT (update), DELETE (remove)."),
        Document(text="Authentication methods include API keys, OAuth2, and JWT tokens for securing API access."),
        Document(text="Status codes: 200 (success), 404 (not found), 500 (server error), 401 (unauthorized)."),
    ]

    query_engine = VectorStoreIndex.from_documents(tech_docs).as_query_engine()

    console.print("[green]✓ Technical knowledge base created[/green]\n")

    # Tools
    @tool
    def query_api_docs(question: str) -> str:
        """Search API documentation and best practices. Use this for questions about APIs, REST, authentication, status codes."""
        response = query_engine.query(question)
        return str(response)

    @tool
    def generate_example_code(language: str) -> str:
        """Generate example code. Input should be programming language name."""
        examples = {
            "python": "import requests\nresponse = requests.get('https://api.example.com/data')\nprint(response.json())",
            "javascript": "fetch('https://api.example.com/data')\n  .then(res => res.json())\n  .then(data => console.log(data));",
            "curl": "curl -X GET 'https://api.example.com/data' -H 'Authorization: Bearer TOKEN'"
        }
        return examples.get(language.lower(), f"Example for {language} not available")

    tools = [query_api_docs, generate_example_code]

    prompt = PromptTemplate.from_template(
        """You are a technical assistant helping developers with API questions.

Available tools:
{tools}

Format:
Question: {input}
Thought: analyze what's needed
Action: [{tool_names}]
Action Input: the input
Observation: result
Final Answer: complete helpful answer

Question: {input}
{agent_scratchpad}"""
    )

    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=5)

    questions = [
        "What HTTP methods are used in REST APIs?",
        "Show me a Python example of making an API call",
    ]

    for question in questions:
        console.print(f"\n[yellow]Question:[/yellow] {question}\n")
        try:
            result = agent_executor.invoke({"input": question})
            console.print(Panel(result['output'], border_style="green"))
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")


def main():
    """Run all examples"""
    console.print(Panel.fit(
        "[bold]Module 4, Example 02: RAG Agent[/bold]\n"
        "Combining agents with RAG for powerful applications",
        border_style="blue"
    ))

    try:
        rag_agent_example()
        specialized_agent()

        console.print("\n" + "="*60)
        console.print("[bold green]✓ Module 4 Complete![/bold green]")
        console.print("\n[cyan]Key Takeaways:[/cyan]")
        console.print("  • Agents can use RAG as a tool")
        console.print("  • @tool decorator simplifies tool creation")
        console.print("  • Agents can combine multiple tools")
        console.print("  • Specialized agents focus on specific domains")
        console.print("  • RAG + Agents = Powerful applications")
        console.print("\n[bold yellow]🎉 Simple Agents completed![/bold yellow]")
        console.print("\n[cyan]Next Module:[/cyan] Complex Workflows with LangGraph")
        console.print("  cd ../module_5_langgraph_workflows")
        console.print("="*60 + "\n")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")


if __name__ == "__main__":
    main()

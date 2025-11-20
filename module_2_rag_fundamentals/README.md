# Module 2: RAG Fundamentals with LlamaIndex

## Overview

RAG (Retrieval Augmented Generation) is a technique that enhances LLM responses by retrieving relevant context from external documents. This module teaches you how to build RAG systems using LlamaIndex.

## What is RAG?

**The Problem**: LLMs are trained on historical data and don't know about your specific documents, company data, or recent information.

**The Solution**: RAG retrieves relevant passages from your documents and includes them in the prompt to the LLM, enabling accurate, context-aware responses.

```
User Question → Retrieve Relevant Docs → LLM + Context → Answer
```

## Key Concepts

### LlamaIndex
**LlamaIndex** (formerly GPT Index) is a data framework specifically designed for LLM applications, particularly RAG.

**Core Components**:
- **Documents**: Your data (text files, PDFs, etc.)
- **Nodes**: Chunks of documents
- **Indexes**: Structures for efficient retrieval
- **Query Engines**: Interface for asking questions
- **Retrievers**: Components that find relevant documents

### Why LlamaIndex?
- Purpose-built for RAG
- Simple, intuitive API
- Flexible document handling
- Multiple index types
- Local embedding support

## Examples

### 01_simple_documents.py
**Goal**: Load and work with documents

**What you'll learn**:
- Creating documents from text
- Document metadata
- Loading from files
- Document preprocessing

```bash
python 01_simple_documents.py
```

---

### 02_basic_index.py
**Goal**: Create your first vector index

**What you'll learn**:
- Building a vector store index
- Local embeddings
- Simple querying

```bash
python 02_basic_index.py
```

---

### 03_query_engine.py
**Goal**: Advanced querying techniques

**What you'll learn**:
- Query engines
- Response synthesis
- Similarity search
- Metadata filtering

```bash
python 03_query_engine.py
```

---

### 04_document_loaders.py
**Goal**: Load various document formats

**What you'll learn**:
- PDF loading
- Text file loading
- Directory loading
- Custom loaders

```bash
python 04_document_loaders.py
```

---

### 05_rag_chatbot.py
**Goal**: Build a document Q&A chatbot

**What you'll learn**:
- Combining RAG with chat
- Context retrieval
- Source attribution
- Complete RAG application

```bash
python 05_rag_chatbot.py
```

## Understanding RAG Flow

```
1. Document Loading
   ├── Load documents from various sources
   └── Extract text and metadata

2. Chunking
   ├── Split documents into manageable pieces
   └── Maintain context boundaries

3. Embedding
   ├── Convert text chunks to vectors
   └── Use local embedding model

4. Indexing
   ├── Store vectors in index
   └── Build retrieval structures

5. Querying
   ├── Convert question to vector
   ├── Find similar document chunks
   └── Generate answer with context
```

## Sample Documents

This module includes sample documents in `sample_docs/`:
- Technology articles
- Programming guides
- Company information
- Technical documentation

You can add your own documents to experiment with!

## Prerequisites

- ✅ Completed Module 1
- ✅ Ollama running with models:
  - `llama3.2` (for generation)
  - `nomic-embed-text` (for embeddings)

Pull embeddings model:
```bash
ollama pull nomic-embed-text
```

## Common Patterns

### Basic RAG
```python
from llama_index import VectorStoreIndex, SimpleDirectoryReader

# Load documents
documents = SimpleDirectoryReader('data').load_data()

# Create index
index = VectorStoreIndex.from_documents(documents)

# Query
query_engine = index.as_query_engine()
response = query_engine.query("Your question")
```

### With Local Embeddings
```python
from llama_index import ServiceContext
from langchain.embeddings import OllamaEmbeddings

# Use local embeddings
embed_model = OllamaEmbeddings(model="nomic-embed-text")
service_context = ServiceContext.from_defaults(embed_model=embed_model)

# Build index with local embeddings
index = VectorStoreIndex.from_documents(
    documents,
    service_context=service_context
)
```

## Troubleshooting

### Embeddings Model Not Found
```bash
ollama pull nomic-embed-text
```

### Slow Indexing
- Indexing can take time for large documents
- This is normal for first-time indexing
- Subsequent queries are fast

### Import Errors
```bash
pip install llama-index sentence-transformers
```

## Key Takeaways

✅ RAG enhances LLMs with external knowledge
✅ LlamaIndex simplifies RAG implementation
✅ Local embeddings ensure privacy
✅ Query engines provide flexible retrieval
✅ RAG enables document Q&A applications

---

**Ready for the next module?** → [Module 3: Vector Databases](../module_3_vector_databases/README.md)

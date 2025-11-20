# Module 3: Vector Databases

## Overview

Vector databases are specialized systems designed to store, index, and query high-dimensional vectors efficiently. This module covers Chroma (vector database) and Superlinked (advanced embeddings).

## What is a Vector Database?

Traditional databases store structured data. **Vector databases** store embeddings (numerical representations) and enable:
- **Semantic search**: Find similar meanings, not just exact matches
- **Persistence**: Save and reload vector indexes
- **Scalability**: Handle millions of vectors efficiently
- **Metadata filtering**: Combine semantic and traditional search

## Key Technologies

### Chroma
**Chroma** is an open-source embedding database designed for AI applications.

**Features**:
- Simple Python API
- Local and cloud deployment
- Metadata filtering
- Multiple distance metrics
- Persistence built-in

### Superlinked
**Superlinked** provides advanced embedding capabilities with:
- Custom vector spaces
- Multi-modal embeddings
- Relevance tuning
- Production-ready pipelines

## Examples

### 01_chroma_basics.py
**Goal**: Get started with Chroma

**What you'll learn**:
- Creating Chroma collections
- Adding documents
- Querying with similarity search
- Persistence

```bash
python 01_chroma_basics.py
```

---

### 02_chroma_with_llamaindex.py
**Goal**: Integrate Chroma with LlamaIndex

**What you'll learn**:
- Using Chroma as LlamaIndex backend
- Persistent RAG systems
- Performance benefits

```bash
python 02_chroma_with_llamaindex.py
```

---

### 03_metadata_filtering.py
**Goal**: Advanced filtering with metadata

**What you'll learn**:
- Complex metadata queries
- Hybrid search (semantic + filters)
- Date and numeric filtering

```bash
python 03_metadata_filtering.py
```

---

### 04_superlinked_basics.py
**Goal**: Introduction to Superlinked

**What you'll learn**:
- Custom embedding spaces
- Multi-field vectors
- Relevance optimization

```bash
python 04_superlinked_basics.py
```

---

### 05_production_rag.py
**Goal**: Build a production-ready RAG system

**What you'll learn**:
- Combining Chroma + Superlinked
- Persistence and updates
- Performance optimization
- Complete application

```bash
python 05_production_rag.py
```

## Vector Database Concepts

### Distance Metrics

1. **Cosine Similarity**: Measures angle between vectors (default)
2. **Euclidean Distance**: Straight-line distance
3. **Dot Product**: Raw similarity score

### When to Use Vector Databases

✅ Use when:
- Building production RAG systems
- Need to persist embeddings
- Working with large document sets
- Require complex filtering
- Need multi-user access

❌ Not needed for:
- Simple demos
- Small document sets (<100 docs)
- Temporary experiments

## Chroma vs In-Memory

```python
# In-Memory (Module 2)
index = VectorStoreIndex.from_documents(docs)  # Lost on restart

# Persistent (Module 3)
chroma_client = chromadb.PersistentClient(path="./db")
collection = chroma_client.create_collection("my_docs")  # Persisted!
```

## Prerequisites

- ✅ Completed Module 2
- ✅ Ollama with embeddings model
- ✅ Chroma installed (`pip install chromadb`)
- ✅ Superlinked installed (`pip install superlinked`)

## Common Patterns

### Basic Chroma Usage
```python
import chromadb

# Create client
client = chromadb.PersistentClient(path="./chroma_db")

# Create collection
collection = client.create_or_get_collection("docs")

# Add documents
collection.add(
    documents=["text 1", "text 2"],
    ids=["id1", "id2"]
)

# Query
results = collection.query(
    query_texts=["search query"],
    n_results=5
)
```

### Chroma with LlamaIndex
```python
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex, StorageContext

# Create Chroma vector store
vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Create index
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context
)
```

## Key Takeaways

✅ Vector databases enable persistent semantic search
✅ Chroma provides simple, powerful vector storage
✅ Metadata filtering combines semantic and structured queries
✅ Superlinked offers advanced embedding customization
✅ Production RAG systems need persistent storage

---

**Ready for the next module?** → [Module 4: Simple Agents](../module_4_simple_agents/README.md)

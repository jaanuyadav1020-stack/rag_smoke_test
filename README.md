
# Day 13 - End-to-End RAG Pipeline

## Project Objective
Build a Retrieval-Augmented Generation application
using synthetic HR and IT policy documents.

## Technologies
- Python
- Hugging Face Embedding API
- BAAI/bge-small-en-v1.5
- ChromaDB
- Groq API
- pytest

## Features
1. Document ingestion
2. Text chunking
3. Metadata extraction
4. Embedding generation
5. Persistent vector storage
6. Top-k semantic retrieval
7. Similarity score calculation
8. Grounded LLM generation
9. Source citations
10. Refusal for unsupported questions
11. 15-question smoke testing

## Execution

Install dependencies:

pip install -r requirements.txt

Configure API keys in .env.

Build the RAG database:

python rag_pipeline.py

Run smoke tests:

python smoke_test.py

## Test Coverage
- 12 answerable questions
- 3 unanswerable questions
- Citation validation
- Keyword validation
- Refusal validation
- Retrieval similarity scores

## Evidence
See the results folder for generated smoke test CSV logs.

## Conclusion
The project demonstrates an end-to-end RAG
pipeline with document retrieval, grounded
generation, citations and refusal handling.

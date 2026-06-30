# Day 3: LangChain Core

## Internship Topic

Day 3 focused on LangChain Core concepts:

- LCEL
- Runnable
- RunnablePassthrough
- RunnableParallel
- Document Q&A with ChromaDB in-memory

## What I Built

### 1. LCEL Practice File

File: `day3_lcel_practice.py`

This file demonstrates three LangChain chain patterns:

1. Simple chain: prompt → LLM → output parser
2. Parallel chain using `RunnableParallel`
3. Passthrough chain using `RunnablePassthrough`

### 2. Document Q&A Chain

File: `day3_doc_qa.py`

This file builds a simple RAG-style document Q&A system.

The flow is:

1. Load `notes.txt`
2. Split the document into chunks
3. Convert chunks into embeddings
4. Store embeddings in ChromaDB in-memory
5. Retrieve relevant chunks for a user question
6. Send the context and question to Groq
7. Return the final answer

## Files

- `.env` — stores Groq API key and model name
- `notes.txt` — sample knowledge document
- `day3_lcel_practice.py` — LCEL and runnable practice
- `day3_doc_qa.py` — document Q&A chain
- `README.md` — project explanation

## Example Questions Tested

- What is LCEL?
- What is RunnableParallel?
- What is ChromaDB used for?
- How does document Q&A work?

## What I Learned

I learned how LangChain components can be connected using LCEL. I also learned how retrievers, vector stores, embeddings, prompts, and LLMs work together in a document Q&A system.
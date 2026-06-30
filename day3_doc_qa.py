import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
    temperature=0,
)

parser = StrOutputParser()


def load_text_file(path: str) -> list[Document]:
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()

    return [
        Document(
            page_content=text,
            metadata={"source": path},
        )
    ]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
        for doc in docs
    )


# 1. Load document
documents = load_text_file("notes.txt")

# 2. Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80,
)

chunks = splitter.split_documents(documents)

# 3. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store chunks in ChromaDB in-memory
vector_store = Chroma(
    collection_name="day3_notes",
    embedding_function=embeddings,
)

vector_store.add_documents(chunks)

# 5. Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# 6. Create prompt
rag_prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI tutor.

Answer the user's question using only the context below.

If the answer is not present in the context, say:
"I don't know based on the provided document."

Context:
{context}

Question:
{question}

Answer:
"""
)

# 7. Build document Q&A chain
rag_chain = (
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
    | rag_prompt
    | llm
    | parser
)


if __name__ == "__main__":
    print("\nDocument Q&A chain is ready.")
    print("Ask questions about notes.txt.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Question: ")

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        answer = rag_chain.invoke(question)

        print("\nAnswer:")
        print(answer)
        print()
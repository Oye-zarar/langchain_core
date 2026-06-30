import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
    temperature=0,
)

parser = StrOutputParser()


# -------------------------------------------------
# Pattern 1: Simple LCEL Chain
# prompt → llm → parser
# -------------------------------------------------

summary_prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI tutor.

Summarize the following text in 3 simple bullet points:

{text}
"""
)

summary_chain = summary_prompt | llm | parser


# -------------------------------------------------
# Pattern 2: RunnableParallel
# Same input goes into multiple chains
# -------------------------------------------------

keyword_prompt = ChatPromptTemplate.from_template(
    """
Extract 5 important keywords from this text.

Return only a comma-separated list.

Text:
{text}
"""
)

question_prompt = ChatPromptTemplate.from_template(
    """
Generate 3 quiz questions from this text:

{text}
"""
)

keyword_chain = keyword_prompt | llm | parser
question_chain = question_prompt | llm | parser


def count_words(input_data: dict) -> int:
    return len(input_data["text"].split())


parallel_chain = RunnableParallel(
    {
        "summary": summary_chain,
        "keywords": keyword_chain,
        "quiz_questions": question_chain,
        "word_count": RunnableLambda(count_words),
    }
)


# -------------------------------------------------
# Pattern 3: RunnablePassthrough
# Pass original input forward
# -------------------------------------------------

explain_prompt = ChatPromptTemplate.from_template(
    """
Explain this topic like I am a beginner.

Topic: {topic}

Use simple language and give one example.
"""
)

explain_chain = (
    {"topic": RunnablePassthrough()}
    | explain_prompt
    | llm
    | parser
)


if __name__ == "__main__":
    sample_text = {
        "text": """
LangChain is a framework for building applications powered by language models.
It helps developers connect prompts, models, memory, tools, retrievers, and output parsers.
LCEL allows developers to compose chains using the pipe operator.
RunnableParallel can run multiple branches using the same input.
RunnablePassthrough forwards input unchanged into a chain.
"""
    }

    print("\n==============================")
    print("Pattern 1: Simple LCEL Chain")
    print("==============================")
    print(summary_chain.invoke(sample_text))

    print("\n==============================")
    print("Pattern 2: RunnableParallel")
    print("==============================")
    result = parallel_chain.invoke(sample_text)

    for key, value in result.items():
        print(f"\n--- {key.upper()} ---")
        print(value)

    print("\n==============================")
    print("Pattern 3: RunnablePassthrough")
    print("==============================")
    print(explain_chain.invoke("RunnablePassthrough in LangChain"))
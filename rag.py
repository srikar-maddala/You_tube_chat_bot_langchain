from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from langchain_core.output_parsers import StrOutputParser


load_dotenv()


# --------------------------------
# 1. Get YouTube transcript
# --------------------------------

video_id = "aircAruvnKk"

transcript_list = YouTubeTranscriptApi().fetch(
    video_id,
    languages=["en"]
)

transcript = " ".join(
    chunk.text for chunk in transcript_list
)


# --------------------------------
# 2. Split transcript into chunks
# --------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.create_documents([transcript])

print("Number of chunks:", len(chunks))


# --------------------------------
# 3. Create embeddings
# --------------------------------

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# --------------------------------
# 4. Create FAISS vector store
# --------------------------------

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

print("Vector store created successfully!")


# --------------------------------
# 5. Create retriever
# --------------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# --------------------------------
# 6. Create LLM
# --------------------------------

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# --------------------------------
# 7. Create PromptTemplate
# --------------------------------

prompt = PromptTemplate(
    template="""
    You are a helpful assistant.

    Answer ONLY from the provided transcript context.

    If the context is insufficient, just say you don't know.

    Context:
    {context}

    Question:
    {question}
    """,
    input_variables=["context", "question"]
)


# --------------------------------
# 8. Format retrieved documents
# --------------------------------

def format_docs(retrieved_docs):

    context_text = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    return context_text


# --------------------------------
# 9. Create parallel chain
# --------------------------------

parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})


# --------------------------------
# 10. Create final RAG chain
# --------------------------------

parser = StrOutputParser()

main_chain = (
    parallel_chain
    | prompt
    | model
    | parser
)


# --------------------------------
# 11. Ask question
# --------------------------------

question = "How does a neural network recognize handwritten digits?"


# --------------------------------
# 12. Run RAG chain
# --------------------------------

response = main_chain.invoke(question)


print("\nAnswer:")
print(response)
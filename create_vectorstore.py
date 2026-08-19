from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

# 1. Get YouTube transcript
video_id = "aircAruvnKk"

transcript_list = YouTubeTranscriptApi().fetch(
    video_id,
    languages=["en"]
)

transcript = " ".join(chunk.text for chunk in transcript_list)

# 2. Split transcript into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.create_documents([transcript])

print("Number of chunks:", len(chunks))

# 3. Create embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# 4. Create FAISS vector store
vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

print("Vector store created successfully!")

query = "How does a neural network recognize handwritten digits?"

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

docs = retriever.invoke(query)

for i, doc in enumerate(docs):
    print(f"\n--- Document {i + 1} ---")
    print(doc.page_content)
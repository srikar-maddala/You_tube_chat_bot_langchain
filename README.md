# YouTube RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to ask questions about the content of a YouTube video.

The project uses **LangChain, OpenAI embeddings, FAISS, and ChatOpenAI** to retrieve relevant transcript information and generate answers grounded in the video transcript.

## 🚀 Project Overview

The application follows a typical RAG pipeline:

```text
YouTube Video
      ↓
YouTube Transcript
      ↓
Text Splitting
      ↓
OpenAI Embeddings
      ↓
FAISS Vector Store
      ↓
Retriever
      ↓
Relevant Context
      ↓
PromptTemplate
      ↓
ChatOpenAI
      ↓
Final Answer
```

The chatbot retrieves relevant sections of the transcript before generating an answer, helping reduce responses that are unrelated to the video's content.

## 🛠️ Technologies Used

* Python
* LangChain
* LangChain OpenAI
* OpenAI API
* YouTube Transcript API
* FAISS
* OpenAI Embeddings
* RecursiveCharacterTextSplitter
* LangChain Runnable components

## 📂 Project Structure

```text
youtube-rag-chatbot/
│
├── rag.py
├── get_transcript.py
├── create_vectorstore.py
├── test_openai.py
├── requirements.txt
├── .gitignore
└── README.md
```

### `get_transcript.py`

Extracts the transcript from the selected YouTube video.

### `create_vectorstore.py`

Splits the transcript into smaller chunks, generates embeddings, and creates the FAISS vector store.

### `rag.py`

Runs the complete RAG pipeline:

* Retrieves relevant documents
* Formats the retrieved context
* Creates the prompt
* Sends the prompt to the LLM
* Returns the final answer

### `test_openai.py`

Used to verify that the OpenAI API key and connection are working correctly.

## 🔑 Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/youtube-rag-chatbot.git
cd youtube-rag-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your OpenAI API key

Create a `.env` file in the project directory:

```text
OPENAI_API_KEY=your_api_key_here
```

**Never upload your `.env` file or API key to GitHub.**

The project uses `python-dotenv` to load the API key from the environment.

## ▶️ Running the Project

Run:

```bash
python rag.py
```

The application will:

1. Retrieve the YouTube transcript.
2. Split the transcript into smaller chunks.
3. Generate vector embeddings.
4. Store the embeddings in FAISS.
5. Retrieve relevant chunks for the question.
6. Pass the retrieved context to the LLM.
7. Generate a grounded answer.

## 🧠 RAG Implementation

### 1. Document Chunking

The transcript is divided into smaller chunks using:

```python
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

Chunking makes the transcript easier to search and allows the retriever to find relevant sections instead of processing the entire transcript for every question.

### 2. Embeddings

The project uses OpenAI's embedding model:

```python
OpenAIEmbeddings(
    model="text-embedding-3-small"
)
```

Embeddings convert text into numerical vector representations that capture semantic meaning.

### 3. Vector Database

FAISS is used to store and search the embeddings efficiently.

```python
vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)
```

### 4. Retrieval

The retriever searches for the most relevant transcript chunks:

```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)
```

### 5. LangChain Chain

The final RAG pipeline uses LangChain Runnable components:

```python
parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

main_chain = (
    parallel_chain
    | prompt
    | model
    | StrOutputParser()
)
```

This connects retrieval, prompt construction, LLM generation, and output parsing into a single chain.

## 💡 Example Questions

You can ask questions such as:

```text
How does a neural network recognize handwritten digits?

What are hidden layers?

What is the role of weights and biases?

Why is ReLU used instead of sigmoid?

How does the network learn?
```

The chatbot answers based on the retrieved transcript context.

## 🔐 Security

The OpenAI API key is stored in a `.env` file and excluded from Git using `.gitignore`.

Never commit API keys, passwords, or other secrets to the repository.

## 🔮 Future Improvements

Planned improvements include:

* Streamlit web interface
* Support for arbitrary YouTube URLs
* Chat history
* Source/document references
* Improved retrieval strategies
* Advanced RAG techniques
* RAG evaluation
* Deployment
* Agentic AI integration

## 📚 What I Learned

Through this project, I implemented and practiced:

* Retrieval-Augmented Generation (RAG)
* LangChain
* PromptTemplate
* Text splitting
* Vector embeddings
* FAISS vector search
* Semantic retrieval
* RunnableParallel
* RunnablePassthrough
* RunnableLambda
* Output parsers
* LLM integration with OpenAI

## 👨‍💻 Author

**Srikar Maddala**

Master's Student — Artificial Intelligence & Robotics

Interested in AI Engineering, Generative AI, RAG, and Agentic AI.

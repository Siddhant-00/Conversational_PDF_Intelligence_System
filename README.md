# Conversational PDF Intelligence System

A conversational RAG (Retrieval-Augmented Generation) application that allows users to upload PDF documents and ask questions about their content.

The project combines document retrieval with Large Language Models to provide context-aware answers instead of relying only on the model's pre-trained knowledge.

---

## What It Does

1. Upload one or more PDF documents.
2. Extract and split the document text into smaller chunks.
3. Convert text chunks into vector embeddings.
4. Store embeddings in a FAISS vector index.
5. Retrieve the most relevant chunks for a user query.
6. Generate responses using a Groq-hosted LLM.
7. Maintain conversation history to support follow-up questions.

---

## Example Use Cases

* Research paper analysis
* Reading technical documentation
* Summarizing long reports
* Question answering over PDFs
* Multi-document knowledge retrieval

---

## Tech Stack

**Frontend**

* Streamlit

**LLM**

* Groq
* Llama 3.3 70B Versatile

**RAG Components**

* LangChain
* FAISS
* HuggingFace Embeddings

**Document Processing**

* PyPDF
* Recursive Character Text Splitter

---

## Features

* Multiple PDF upload support
* Conversational question answering
* History-aware retrieval
* Session-based chat memory
* Source page references
* Downloadable chat history
* Document analytics dashboard

---

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

## Running Locally

Clone the repository:

```bash
git clone <repository-url>
cd Conversational_PDF_Intelligence_System
```

Create a virtual environment:

```bash
python -m venv myproject2
```

Activate it:

### Windows

```bash
myproject2\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

---

## How Retrieval Works

When a user asks a question:

1. The query is converted into an embedding.
2. FAISS retrieves the most relevant document chunks.
3. Retrieved context is combined with conversation history.
4. The context is passed to the LLM.
5. The model generates a grounded response based on the retrieved information.

---

## Future Improvements

Some ideas I would like to explore:

* Hybrid Search (BM25 + Vector Search)
* Reranking pipelines
* Multi-modal document support
* Persistent vector storage
* User authentication
* Cloud deployment

---

## Author

Siddhant Jain

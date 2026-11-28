# RAG Bot V3.0: Chat With Your Documents (Hybrid Retrieval)

A Streamlit app that lets you upload a PDF or TXT file and ask questions about it. It combines keyword search (BM25) with semantic vector search (ChromaDB), rewrites follow-up questions using the chat history, and answers with Google Gemini using only the retrieved text.

This is the latest of three iterations: [V1](https://github.com/sreyalakshmimk3-asw/RAG-AI-Data-Bot) (semantic search) → [V2](https://github.com/sreyalakshmimk3-asw/AI-Data-Bot-V2) (hybrid retrieval) → **V3** (Streamlit app, conversational memory).

## Features
- **Hybrid retrieval:** top 3 chunks from semantic search (ChromaDB) and top 3 from keyword search (BM25), combined and de-duplicated; the first 4 unique chunks go to the model
- **Follow-up question rewriting:** an LLM call turns vague follow-ups such as "How much does it cost?" into standalone questions using recent chat history
- **Conversation memory:** the last 5 turns are kept in the Streamlit session (cleared when the session ends or you press "Clear Conversation")
- **Grounded answers:** the prompt tells the model to answer only from the retrieved context and to say when the document does not contain the answer
- **Indexing runs once per uploaded file** (Streamlit caching), so chatting is fast after the first load

## Architecture
1. **Ingest:** PDF/TXT → `RecursiveCharacterTextSplitter` (500 characters, 100 overlap) → embeddings (`all-MiniLM-L6-v2`) stored in ChromaDB, plus a BM25 index over the same chunks
2. **Query:** user question + recent history → Gemini rewrites it as a standalone question
3. **Retrieve:** semantic results + keyword results → de-duplicate → top 4 chunks
4. **Generate:** chunks + history + question → Gemini answers from the context only

## Tech stack
Python, Streamlit, LangChain, ChromaDB, Rank-BM25, Hugging Face Sentence-Transformers (`all-MiniLM-L6-v2`), Google Gemini (`gemini-2.5-flash`)

## How to run
1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/sreyalakshmimk3-asw/RAG-3.0.git
   cd RAG-3.0
   pip install -r requirements.txt
   ```
2. Get a free API key from [Google AI Studio](https://aistudio.google.com/) and set it (or paste it into the app when asked):
   ```bash
   export GOOGLE_API_KEY="your-key-here"
   ```
3. Start the app:
   ```bash
   streamlit run app.py
   ```

Never commit your API key to the repository.

## Repository contents
- `app.py`: the Streamlit application (run this)
- `requirements.txt`: dependencies
- `RAG3.0.ipynb`: the original notebook copy of the same code

## Limitations and next steps
- Retrieval quality has not been formally evaluated yet. A good next step is a small set of question-and-answer pairs from a test document, then comparing semantic-only, BM25-only and hybrid retrieval.
- Merging is simple concatenation with de-duplication, not score-based re-ranking; a re-ranker would be a natural upgrade.
- One document at a time; history is not saved between sessions.

## Author
Sreyalakshmi M K, M.Sc. Applied Statistics & Data Analytics, Amrita School of Arts and Sciences, Kochi

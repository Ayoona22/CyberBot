# Banking Fraud RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built using:
- Google Gemini API
- ChromaDB (persistent vector database)
- HuggingFace sentence-transformer embeddings
- Flask backend
- HTML/CSS frontend
The chatbot answers questions using a custom knowledge base (PDF documents) stored in ChromaDB and enhances responses using Gemini.

# Features
- PDF ingestion and chunking
- Persistent Chroma vector database
- Semantic similarity search
- Gemini-powered answer generation
- Custom web-based chat UI
- Retrieval-Augmented Generation (RAG)
- Uses knowledge base first, then model knowledge if needed

# Project Structure
```
project/
│
├── data/                     # PDF files<br />
├── chroma_db/                # Stored vector database
├── ingest.py                 # PDF ingestion script
├── app.py                    # Flask backend
├── templates/
│     └── index.html          # Chat UI
├── .env                      # Gemini API key
├── requirements.txt
└── README.md`
```

# Installation
## Clone the Repository
```
git clone <your-repo-url>
cd project
```

## Create Virtual Environment (Recommended)
```
python -m venv venv
venv\Scripts\activate    # Windows
```

## Install Dependencies
```
pip install flask python-dotenv google-genai langchain-huggingface langchain-chroma chromadb sentence-transformers
```

# Gemini API Setup
- Go to: https://aistudio.google.com/app/apikey
- Generate an API key
- Create a .env file in the root folder:
`GEMINI_API_KEY=your_api_key_here`

 Step 1: Ingest PDF Documents
Place your PDFs inside the data/ folder.
Run:
```
python ingest.py
```
This will:
- Load PDFs
- Split into chunks
- Generate embeddings
- Store them in chroma_db/

 Step 2: Run the Chatbot
```
python app.py
```
Open in browser:
```
http://127.0.0.1:5000
```

# How It Works (RAG Flow)
- User asks a question
- ChromaDB retrieves top relevant chunks
- Context is injected into prompt
- Gemini generates final response
- Answer displayed in UI

# Prompt Strategy
The chatbot:
- Uses knowledge base first
- If insufficient context, answers using Gemini’s knowledge
- Ensures structured, expert-level responses

# Dependencies
- Flask
- google-genai
- langchain-huggingface
- langchain-chroma
- chromadb
- sentence-transformers
- python-dotenv

# License
This project is for educational and research purposes.

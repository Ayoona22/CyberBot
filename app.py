import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from google import genai

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# -------------------------
# Load Environment Variables
# -------------------------
load_dotenv()

# -------------------------
# Configure Gemini Client
# -------------------------
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# -------------------------
# Initialize Flask
# -------------------------
app = Flask(__name__)

# -------------------------
# Load Chroma DB
# -------------------------
CHROMA_PATH = "chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embedding_model,
    collection_name="banking_fraud_knowledge"
)

# -------------------------
# Routes
# -------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    try:
        user_query = request.json.get("message")

        if not user_query:
            return jsonify({"reply": "No message received."})

        # 1️⃣ Retrieve relevant documents
        docs = db.similarity_search(user_query, k=3)

        context = "\n\n".join([doc.page_content for doc in docs])

        # 2️⃣ Build RAG prompt
        prompt = f"""
You are a banking fraud expert assistant.

First, use the provided context to answer the question accurately.

If the answer is clearly available in the context, base your response primarily on that information.

If the context does not contain sufficient information to answer the question, you may use your own knowledge to provide a helpful and accurate response.

Context:
{context}

Question:
{user_query}
"""


        # 3️⃣ Call Gemini
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        answer = response.text

        return jsonify({"reply": answer})

    except Exception as e:
        return jsonify({"reply": f"Error: {str(e)}"})


# -------------------------
# Run App
# -------------------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)

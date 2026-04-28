import re
import shutil
from pathlib import Path
from typing import List, Dict, Tuple

from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import numpy as np
except Exception:
    np = None


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = None  # no Flask-side upload limit

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

STORE: Dict[str, object] = {
    "pdf_name": None,
    "full_text": "",
    "chunks": [],
    "chunk_embeddings": None,
    "model": None,
}

INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PDF Q&A Local App</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
    }
    .container {
      max-width: 1100px;
      margin: 0 auto;
      padding: 24px;
    }
    .card {
    width:1100px;
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 16px;
      padding: 20px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.2);
      margin-bottom: 20px;
    }
    h1, h2 { margin-top: 0; }
    .muted { color: #94a3b8; }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }
    @media (max-width: 900px) {
      .row { grid-template-columns: 1fr; }
    }
    input[type="file"], input[type="text"] {
      width: 100%;
      padding: 14px;
      border-radius: 12px;
      border: 1px solid #334155;
      background: #0b1220;
      color: #e2e8f0;
      outline: none;
    }
    button {
      border: none;
      background: #2563eb;
      color: white;
      padding: 12px 18px;
      border-radius: 12px;
      cursor: pointer;
      font-weight: bold;
      margin-top: 12px;
      margin-right: 10px;
    }
    button:hover { background: #1d4ed8; }
    button.secondary { background: #334155; }
    button.secondary:hover { background: #475569; }
    .status {
      padding: 12px;
      border-radius: 12px;
      margin-top: 12px;
      background: #0b1220;
      border: 1px solid #334155;
      white-space: pre-wrap;
    }
    .answer, .results {
      background: #0b1220;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 16px;
      margin-top: 12px;
      white-space: pre-wrap;
      line-height: 1.6;
    }
    .result-item {
      padding: 14px;
      margin-top: 10px;
      background: #111827;
      border: 1px solid #1f2937;
      border-radius: 12px;
    }
    .small { font-size: 13px; color: #94a3b8; }
    .tag {
      display: inline-block;
      padding: 6px 10px;
      border-radius: 999px;
      background: #1e293b;
      color: #cbd5e1;
      font-size: 12px;
      margin-bottom: 8px;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>PDF Q&A Web App</h1>
      <p class="muted">Upload a PDF, then ask questions from it or search anything inside it.</p>
      <input type="file" id="pdfFile" accept="application/pdf" />
      <div>
        <button onclick="uploadPdf()">Upload PDF</button>
        <button class="secondary" onclick="clearPdf()">Clear Current PDF</button>
      </div>
      <div class="status" id="uploadStatus">No PDF uploaded yet.</div>
    </div>

    <div class="row">
      <div class="card">
        <h2>Ask a Question</h2>
        <input type="text" id="questionInput" placeholder="Example: What is the main conclusion of this PDF?" />
        <button onclick="askQuestion()">Ask</button>
        <div class="answer" id="answerBox">Your answer will appear here.</div>
      </div>

      
    </div>
  </div>

  <script>
    async function uploadPdf() {
      const fileInput = document.getElementById('pdfFile');
      const status = document.getElementById('uploadStatus');

      if (!fileInput.files.length) {
        status.textContent = 'Please choose a PDF first.';
        return;
      }

      const formData = new FormData();
      formData.append('pdf', fileInput.files[0]);

      status.textContent = 'Uploading and indexing PDF... Please wait.';

      try {
        const response = await fetch('/upload', {
          method: 'POST',
          body: formData
        });
        const data = await response.json();
        status.textContent = data.message || 'Done.';
      } catch (error) {
        status.textContent = 'Upload failed: ' + error.message;
      }
    }

    async function askQuestion() {
      const question = document.getElementById('questionInput').value.trim();
      const answerBox = document.getElementById('answerBox');

      if (!question) {
        answerBox.textContent = 'Please type a question.';
        return;
      }

      answerBox.textContent = 'Thinking...';

      try {
        const response = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question })
        });
        const data = await response.json();

        if (data.error) {
          answerBox.textContent = data.error;
          return;
        }

        answerBox.textContent = data.answer;
      } catch (error) {
        answerBox.textContent = 'Error: ' + error.message;
      }
    }

    async function searchPdf() {
      const query = document.getElementById('searchInput').value.trim();
      const resultsBox = document.getElementById('searchResults');

      if (!query) {
        resultsBox.textContent = 'Please type something to search.';
        return;
      }

      resultsBox.textContent = 'Searching...';

      try {
        const response = await fetch('/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query })
        });
        const data = await response.json();

        if (data.error) {
          resultsBox.textContent = data.error;
          return;
        }

        if (!data.results.length) {
          resultsBox.textContent = 'No matching results found.';
          return;
        }

        resultsBox.innerHTML = data.results.map((item, index) => `
          <div class="result-item">
            <div class="tag">Result ${index + 1}</div>
            <div class="small">Score: ${item.score}</div>
            <div>${escapeHtml(item.text)}</div>
          </div>
        `).join('');
      } catch (error) {
        resultsBox.textContent = 'Error: ' + error.message;
      }
    }

    async function clearPdf() {
      const status = document.getElementById('uploadStatus');
      try {
        const response = await fetch('/clear', { method: 'POST' });
        const data = await response.json();
        status.textContent = data.message;
        document.getElementById('answerBox').textContent = 'Your answer will appear here.';
        document.getElementById('searchResults').textContent = 'Search results will appear here.';
      } catch (error) {
        status.textContent = 'Error: ' + error.message;
      }
    }

    function escapeHtml(str) {
      return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
    }
  </script>
</body>
</html>
"""

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()

def extract_text_from_pdf(pdf_path: Path) -> str:
    if fitz is None:
        raise RuntimeError("PyMuPDF is not installed. Run: pip install pymupdf")

    text_parts = []
    doc = fitz.open(pdf_path)
    for page in doc:
        text_parts.append(page.get_text("text"))
    doc.close()
    return "\n".join(text_parts)

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> List[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks

def get_embedding_model():
    if STORE["model"] is None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed. Run: pip install sentence-transformers")
        STORE["model"] = SentenceTransformer("all-MiniLM-L6-v2")
    return STORE["model"]

def build_index(text: str):
    chunks = chunk_text(text)
    if not chunks:
        raise RuntimeError("Could not extract usable text from the PDF.")

    model = get_embedding_model()
    embeddings = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)

    STORE["chunks"] = chunks
    STORE["chunk_embeddings"] = embeddings
    STORE["full_text"] = text

def cosine_search(query: str, top_k: int = 5) -> List[Tuple[float, str]]:
    if np is None:
        raise RuntimeError("numpy is not installed. Run: pip install numpy")

    if STORE["chunk_embeddings"] is None or not STORE["chunks"]:
        raise RuntimeError("No PDF indexed yet. Please upload a PDF first.")

    model = get_embedding_model()
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    scores = np.dot(STORE["chunk_embeddings"], q_emb)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), STORE["chunks"][int(i)]) for i in top_indices]

def keyword_search(query: str, top_k: int = 5) -> List[Tuple[float, str]]:
    if not STORE["chunks"]:
        raise RuntimeError("No PDF indexed yet. Please upload a PDF first.")

    q_words = [w.lower() for w in re.findall(r"\w+", query)]
    scored = []

    for chunk in STORE["chunks"]:
        lower_chunk = chunk.lower()
        score = sum(lower_chunk.count(word) for word in q_words)
        if score > 0:
            scored.append((float(score), chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

def answer_from_context(question: str, contexts: List[str]) -> str:
    if not contexts:
        return "I could not find a relevant answer in the uploaded PDF."

    answer = (
        f"Based on the uploaded PDF, here is the most relevant answer I found for: '{question}'\n\n"
        f"{contexts[0]}"
    )

    if len(contexts) > 1:
        answer += "\n\nAdditional supporting parts were also found in the PDF."

    return answer

def reset_store():
    STORE["pdf_name"] = None
    STORE["full_text"] = ""
    STORE["chunks"] = []
    STORE["chunk_embeddings"] = None

@app.route("/")
def index():
    return render_template_string(INDEX_HTML)

@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "pdf" not in request.files:
        return jsonify({"error": "No file part named 'pdf' found."}), 400

    file = request.files["pdf"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Please upload a PDF file only."}), 400

    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
    UPLOAD_DIR.mkdir(exist_ok=True)

    filename = secure_filename(file.filename)
    pdf_path = UPLOAD_DIR / filename
    file.save(pdf_path)

    try:
        text = extract_text_from_pdf(pdf_path)
        text = normalize_text(text)

        if not text:
            return jsonify({"error": "No readable text found inside this PDF."}), 400

        reset_store()
        STORE["pdf_name"] = filename
        build_index(text)

        return jsonify({
            "message": f"PDF uploaded successfully: {filename}\nIndexed {len(STORE['chunks'])} text chunks. You can now ask questions or search inside the PDF."
        })
    except Exception as e:
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500

@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Question is required."}), 400

    if not STORE["chunks"]:
        return jsonify({"error": "Please upload a PDF first."}), 400

    try:
        semantic_hits = cosine_search(question, top_k=3)
        contexts = [text for _, text in semantic_hits]
        answer = answer_from_context(question, contexts)

        return jsonify({
            "answer": answer
        })
    except Exception as e:
        return jsonify({"error": f"Failed to answer question: {str(e)}"}), 500

@app.route("/search", methods=["POST"])
def search_inside_pdf():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()

    if not query:
        return jsonify({"error": "Search query is required."}), 400

    if not STORE["chunks"]:
        return jsonify({"error": "Please upload a PDF first."}), 400

    try:
        keyword_hits = keyword_search(query, top_k=5)
        if not keyword_hits:
            keyword_hits = cosine_search(query, top_k=5)

        results = [{"score": round(score, 4), "text": text} for score, text in keyword_hits]
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": f"Search failed: {str(e)}"}), 500

@app.route("/clear", methods=["POST"])
def clear_pdf():
    reset_store()
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    return jsonify({"message": "Current PDF cleared successfully."})

if __name__ == "__main__":
    print("Starting PDF Q&A app on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)
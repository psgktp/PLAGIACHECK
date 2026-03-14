import os
import io
import json
import math
import re
import uuid
import time
import threading
from collections import Counter
from io import BytesIO
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ---------- GEMINI SETUP ----------
try:
    import google.generativeai as genai
    _GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
    _GEMINI_FALLBACK_KEY = os.getenv("GEMINI_FALLBACK_KEY", "AIzaSyDPfh3fDMI6PcQ9PbeXwh1GpYlPqd8133g")
    
    # Use primary if available, otherwise switch to fallback
    _ACTIVE_KEY = _GEMINI_KEY if _GEMINI_KEY else _GEMINI_FALLBACK_KEY

    if _ACTIVE_KEY:
        genai.configure(api_key=_ACTIVE_KEY)
        _GEMINI_MODEL = genai.GenerativeModel("gemini-2.5-flash")
        _GEMINI_AVAILABLE = True
    else:
        _GEMINI_AVAILABLE = False
except Exception:
    _GEMINI_AVAILABLE = False
from flask import Flask, render_template, request, session, redirect, Response
from werkzeug.utils import secure_filename
import pypdf
import docx
from pymongo import MongoClient
import gridfs

# ReportLab imports
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph,
    Spacer, HRFlowable, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


app = Flask(__name__)
app.secret_key = "plagiarism_checker_secret"

# ---------- MONGODB SETUP ----------

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)

# Startup check — fail fast if MongoDB is not running locally
if os.getenv("VERCEL") != "1":
    try:
        client.admin.command("ping")
        print(f"✅ MongoDB connected successfully ({MONGO_URI})")
    except Exception as e:
        print("=" * 55)
        print("  ❌ ERROR: Cannot connect to MongoDB!")
        print("  " + "-" * 51)
        print("  Make sure MongoDB is running before starting the app.")
        print("=" * 55)
        raise SystemExit(1)

db = client["plag_check"]
fs = gridfs.GridFS(db)
results_collection = db["results"]
uploads_collection = db["uploads"]   # metadata about uploaded files
sessions_collection = db["sessions"] # tracks session activity timestamps

# Keep local folders as fallback / temp workspace
UPLOAD_FOLDER = "/tmp/uploads" if os.getenv("VERCEL") == "1" else "uploads"
RESULT_FOLDER = "/tmp/results" if os.getenv("VERCEL") == "1" else "results"
REFERENCE_FOLDER = "/tmp/references" if os.getenv("VERCEL") == "1" else "references"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(REFERENCE_FOLDER, exist_ok=True)

# ---------- SESSION MANAGEMENT ----------

SESSION_TIMEOUT_MINUTES = 5

def get_sid():
    """Return the current session's unique ID."""
    return session.get("sid", "unknown")

def cleanup_session_data(sid):
    """Delete ALL MongoDB data for a given session ID."""
    try:
        for f in fs.find({"session_id": sid}):
            fs.delete(f._id)
        uploads_collection.delete_many({"session_id": sid})
        results_collection.delete_many({"session_id": sid})
        sessions_collection.delete_one({"sid": sid})
    except Exception as e:
        print(f"cleanup_session_data error for {sid[:8]}: {e}")

def _background_cleanup():
    """Daemon thread: every 60 s, purge sessions idle for > SESSION_TIMEOUT_MINUTES."""
    while True:
        try:
            cutoff = datetime.now() - timedelta(minutes=SESSION_TIMEOUT_MINUTES)
            expired = list(sessions_collection.find({"last_activity": {"$lt": cutoff}}))
            for sess in expired:
                print(f"\U0001f9f9 Auto-cleaning idle session: {sess['sid'][:8]}...")
                cleanup_session_data(sess["sid"])
        except Exception as e:
            print(f"Background cleanup error: {e}")
        time.sleep(60)

# Start background cleanup daemon (dies automatically when Flask exits)
_cleanup_thread = threading.Thread(target=_background_cleanup, daemon=True)
_cleanup_thread.start()
print("\u23f1\ufe0f  Session cleanup thread started (idle timeout: 5 min)")

# ---------- UTILITIES ----------

def extract_text_from_bytes(file_bytes, filename):
    """Extract text from file bytes based on extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".txt":
        return file_bytes.decode("utf-8", errors="ignore")
    elif ext == ".docx":
        return "\n".join(p.text for p in docx.Document(io.BytesIO(file_bytes)).paragraphs)
    elif ext == ".pdf":
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
    return ""

def extract_text(filepath):
    """Extract text from a local file (legacy helper)."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".txt":
        return open(filepath, "r", encoding="utf-8", errors="ignore").read()
    elif ext == ".docx":
        return "\n".join(p.text for p in docx.Document(filepath).paragraphs)
    elif ext == ".pdf":
        try:
            reader = pypdf.PdfReader(filepath)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return ""
    return ""

def preprocess(text):
    return text.lower().strip()

def compute_similarity_matrix(texts):
    """Pure Python implementation of TF-IDF and Cosine Similarity."""
    if not texts: return []
    tokenized = [re.findall(r'(?u)\b\w\w+\b', t.lower()) for t in texts]
    num_docs = len(texts)
    df = Counter()
    for tokens in tokenized:
        for w in set(tokens): df[w] += 1
    idf = {w: math.log((1 + num_docs) / (1 + c)) + 1 for w, c in df.items()}
    tfidf_docs = []
    for tokens in tokenized:
        tf = Counter(tokens)
        vec = {w: c * idf[w] for w, c in tf.items()}
        norm = math.sqrt(sum(v**2 for v in vec.values()))
        if norm > 0: vec = {w: v / norm for w, v in vec.items()}
        tfidf_docs.append(vec)
    sim_matrix = []
    for i in range(num_docs):
        row = []
        for j in range(num_docs):
            if i == j:
                row.append(1.0)
            else:
                d1, d2 = tfidf_docs[i], tfidf_docs[j]
                if len(d1) < len(d2): dot = sum(v * d2.get(w, 0) for w, v in d1.items())
                else: dot = sum(v * d1.get(w, 0) for w, v in d2.items())
                row.append(min(max(dot, 0.0), 1.0))
        sim_matrix.append(row)
    return sim_matrix

def save_file_to_mongo(file_obj, category="upload"):
    """Save an uploaded file to MongoDB GridFS and return (gridfs_id, filename, text)."""
    sid = get_sid()
    filename = secure_filename(file_obj.filename)
    file_bytes = file_obj.read()

    # Overwrite if file with same name, category, AND session exists
    existing_meta = uploads_collection.find_one({
        "filename": filename, "category": category, "session_id": sid
    })
    if existing_meta:
        try:
            fs.delete(existing_meta["gridfs_id"])
        except Exception:
            pass
        uploads_collection.delete_one({"_id": existing_meta["_id"]})

    # Store in GridFS — tagged with session_id
    gridfs_id = fs.put(
        file_bytes,
        filename=filename,
        category=category,
        session_id=sid,
        upload_date=datetime.now()
    )

    # Store metadata — tagged with session_id
    uploads_collection.insert_one({
        "gridfs_id": gridfs_id,
        "filename": filename,
        "category": category,
        "session_id": sid,
        "upload_date": datetime.now(),
        "size_bytes": len(file_bytes)
    })

    text = extract_text_from_bytes(file_bytes, filename)
    return gridfs_id, filename, text

def save_results_to_mongo(results_data, result_type="internal"):
    """Save analysis results to MongoDB, scoped to the current session."""
    doc = {
        "type": result_type,
        "data": results_data,
        "session_id": get_sid(),
        "created_at": datetime.now()
    }
    results_collection.insert_one(doc)

def get_latest_results(result_type="internal"):
    """Get the most recent result from MongoDB for the current session."""
    result = results_collection.find_one(
        {"type": result_type, "session_id": get_sid()},
        sort=[("created_at", -1)]
    )
    if result:
        return result["data"]
    return None


# ---------- AI DETECTION UTILITIES ----------

# Common transition words/phrases that AI overuses
_AI_TRANSITION_WORDS = {
    "furthermore", "moreover", "additionally", "consequently", "nevertheless",
    "nonetheless", "henceforth", "subsequently", "accordingly", "thus",
    "hence", "therefore", "meanwhile", "likewise", "similarly",
    "in conclusion", "in summary", "in addition", "as a result",
    "on the other hand", "in other words", "for instance", "for example",
    "it is important to note", "it is worth noting", "it is essential",
    "in today's world", "in the modern era", "in this day and age",
    "plays a crucial role", "plays a vital role", "plays an important role",
    "serves as a", "acts as a", "it can be argued",
    "one of the most", "it is widely recognized", "it goes without saying",
    "in the realm of", "when it comes to", "in terms of",
    "a wide range of", "a variety of", "a plethora of",
    "significantly", "effectively", "efficiently", "ultimately",
    "comprehensive", "innovative", "crucial", "vital", "essential",
    "diverse", "robust", "seamless", "leverage", "utilize",
    "facilitate", "enhance", "foster", "underscore", "delve",
    "landscape", "paradigm", "framework", "multifaceted", "nuanced",
    "transformative", "groundbreaking", "cutting-edge", "state-of-the-art",
    "tapestry", "ever-evolving", "overarching", "holistic",
}

_AI_FORMULAIC_STARTS = [
    r"^in today'?s",
    r"^in the modern",
    r"^in this day and age",
    r"^it is (important|worth|essential|crucial|vital)",
    r"^(this|these|those) (is|are|has|have|play)",
    r"^one of the (most|key|main|primary)",
    r"^(overall|in conclusion|to summarize|in summary|to sum up)",
    r"^(furthermore|moreover|additionally|consequently|however|nevertheless)",
    r"^(as a result|on the other hand|in other words)",
    r"^the (importance|significance|impact|role|concept) of",
]

def _sentence_split(text):
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 5]

def _word_list(text):
    """Extract lowercase words."""
    return re.findall(r'\b[a-z]+\b', text.lower())

def calculate_perplexity_score(text):
    """
    Measure how predictable/smooth the text is.
    AI text uses common, predictable word combinations.
    Returns 0-100 where higher = more likely AI.
    """
    words = _word_list(text)
    if len(words) < 20:
        return 50

    word_counts = Counter(words)
    total = len(words)
    unique = len(word_counts)

    # 1. Entropy-based measure
    entropy = 0
    for count in word_counts.values():
        prob = count / total
        if prob > 0:
            entropy -= prob * math.log2(prob)

    max_entropy = math.log2(unique) if unique > 1 else 1
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0

    # 2. Hapax legomena ratio (words appearing once)
    #    AI text has fewer rare/unique words
    hapax = sum(1 for c in word_counts.values() if c == 1)
    hapax_ratio = hapax / unique if unique > 0 else 0
    # Human text typically: 0.5-0.7 hapax ratio, AI: 0.6-0.85
    # But for shorter texts it's reversed — AI reuses fewer words

    # 3. Average word length (AI tends toward medium-length, avoids very short/long)
    avg_word_len = sum(len(w) for w in words) / total
    # AI avg is typically 4.5-5.5, human is more variable 3.5-6.5
    word_len_score = max(0, 1 - abs(avg_word_len - 5.0) / 2.0)

    # Combine signals
    entropy_score = (1 - norm_entropy) * 55
    smoothness_score = word_len_score * 45

    ai_score = entropy_score + smoothness_score
    return round(max(0, min(100, ai_score)), 1)

def calculate_burstiness_score(text):
    """
    Measure sentence length uniformity.
    AI text has remarkably uniform sentence lengths.
    Returns 0-100 where higher = more likely AI.
    """
    sentences = _sentence_split(text)
    if len(sentences) < 3:
        return 50

    lengths = [len(s.split()) for s in sentences]
    mean_len = sum(lengths) / len(lengths)

    if mean_len == 0:
        return 50

    variance = sum((l - mean_len) ** 2 for l in lengths) / len(lengths)
    std_dev = math.sqrt(variance)
    cv = std_dev / mean_len

    # AI text typically has CV of 0.15-0.40
    # Human text typically has CV of 0.45-1.0+
    # Map: CV < 0.2 → ~95, CV 0.3 → ~75, CV 0.5 → ~45, CV 0.8+ → ~15
    if cv < 0.15:
        ai_score = 98
    elif cv < 0.5:
        ai_score = 98 - (cv - 0.15) * (98 - 40) / 0.35
    else:
        ai_score = max(5, 40 - (cv - 0.5) * 60)

    # Bonus: check if sentences cluster around a narrow band
    # AI loves 15-25 word sentences
    in_sweet_spot = sum(1 for l in lengths if 12 <= l <= 28) / len(lengths)
    if in_sweet_spot > 0.7:
        ai_score = min(100, ai_score + 15)

    return round(max(0, min(100, ai_score)), 1)

def calculate_vocabulary_richness(text):
    """
    AI text uses a moderate, "safe" vocabulary — not too simple, not too complex.
    Detects the telltale polished-but-generic word choices.
    Returns 0-100 where higher = more likely AI.
    """
    words = _word_list(text)
    if len(words) < 20:
        return 50

    total = len(words)
    unique = len(set(words))

    # 1. Type-Token Ratio adjusted for length (Guiraud's index)
    guiraud = unique / math.sqrt(total)
    # Typical: Human 6-9, AI 5-7 (AI is slightly less diverse)
    # But more importantly, AI has a "medium" feel

    # 2. Proportion of "AI-favorite" words
    text_lower = text.lower()
    ai_word_hits = 0
    for word in _AI_TRANSITION_WORDS:
        count = text_lower.count(word)
        if count > 0:
            ai_word_hits += count

    ai_word_density = ai_word_hits / (total / 100)  # per 100 words

    # 3. Long word ratio (AI uses more medium-long words)
    long_words = sum(1 for w in words if len(w) >= 8)
    long_ratio = long_words / total

    # Score components
    # AI word density: 0-2 = low, 3-6 = medium, 7+ = very AI
    density_score = min(100, ai_word_density * 15)

    # Guiraud: If very average (5.5-7.5), more likely AI
    guiraud_diff = abs(guiraud - 6.5)
    guiraud_score = max(0, min(100, (3 - guiraud_diff) / 3 * 60))

    # Long word ratio: AI uses 15-25%, less variation
    long_score = 0
    if 0.12 <= long_ratio <= 0.30:
        long_score = 50 + (1 - abs(long_ratio - 0.20) / 0.10) * 30

    ai_score = density_score * 0.50 + guiraud_score * 0.25 + long_score * 0.25
    return round(max(0, min(100, ai_score)), 1)

def calculate_repetition_score(text):
    """
    Detect structural repetition patterns common in AI text:
    - Formulaic sentence starters
    - Repeated phrase structures
    - Predictable paragraph patterns
    Returns 0-100 where higher = more likely AI.
    """
    sentences = _sentence_split(text)
    words = _word_list(text)

    if len(words) < 30 or len(sentences) < 2:
        return 50

    # 1. Formulaic sentence starters
    formulaic_count = 0
    for sent in sentences:
        sent_lower = sent.lower().strip()
        for pattern in _AI_FORMULAIC_STARTS:
            if re.match(pattern, sent_lower):
                formulaic_count += 1
                break

    formulaic_rate = formulaic_count / len(sentences) if sentences else 0

    # 2. Sentence starter diversity
    starters = [s.split()[0].lower() if s.split() else "" for s in sentences]
    starter_unique = len(set(starters))
    starter_diversity = starter_unique / len(starters) if starters else 1
    # AI tends to reuse starters: "The...", "This...", "It..."
    # Low diversity → more AI
    starter_score = max(0, (1 - starter_diversity) * 80)

    # 3. Trigram repetition
    trigrams = [' '.join(words[i:i+3]) for i in range(len(words)-2)]
    trigram_counts = Counter(trigrams)
    repeated = sum(1 for c in trigram_counts.values() if c > 1)
    trigram_rate = repeated / len(trigram_counts) if trigram_counts else 0

    # 4. Connective phrase density
    text_lower = text.lower()
    connective_phrases = [
        "in order to", "as well as", "such as", "due to",
        "based on", "in terms of", "with respect to",
        "as a result", "on the other hand", "in addition to",
        "not only", "but also", "whether it", "regardless of",
    ]
    connective_hits = sum(text_lower.count(p) for p in connective_phrases)
    connective_density = connective_hits / (len(words) / 100)

    # Combine
    ai_score = (
        formulaic_rate * 120 * 0.30 +
        starter_score * 0.20 +
        min(100, trigram_rate * 250) * 0.20 +
        min(100, connective_density * 20) * 0.30
    )

    return round(max(0, min(100, ai_score)), 1)

def _sentence_ai_score(sent, overall_metrics):
    """Score an individual sentence for AI likelihood."""
    words = _word_list(sent)
    sent_lower = sent.lower().strip()

    if len(words) < 4:
        return 50

    score = 0
    signals = 0

    # 1. Formulaic start?
    for pattern in _AI_FORMULAIC_STARTS:
        if re.match(pattern, sent_lower):
            score += 85
            signals += 1
            break
    else:
        score += 35
        signals += 1

    # 2. Contains AI-favorite words?
    ai_hits = sum(1 for w in _AI_TRANSITION_WORDS if w in sent_lower)
    if ai_hits >= 3:
        score += 90
    elif ai_hits >= 2:
        score += 75
    elif ai_hits >= 1:
        score += 55
    else:
        score += 25
    signals += 1

    # 3. Sentence length in the "sweet spot" (15-25 words)?
    wlen = len(words)
    if 13 <= wlen <= 27:
        score += 65
    elif 8 <= wlen <= 35:
        score += 40
    else:
        score += 20
    signals += 1

    # 4. Smooth/polished feel (no contractions, informal language)
    informal_markers = ["n't", "'m", "'re", "'ve", "'ll", "'d", "gonna", "wanna",
                        "kinda", "gotta", "lol", "btw", "imo", "tbh"]
    has_informal = any(m in sent_lower for m in informal_markers)
    if not has_informal:
        score += 60
    else:
        score += 15
    signals += 1

    final = score / signals if signals > 0 else 50
    return round(max(0, min(100, final)), 1)

def call_gemini_api(text, use_fallback=False):
    """
    Use Gemini API to detect if text is AI-generated.
    Returns dict with score (0-100), verdict, explanation, and highlights.
    Returns None if API is unavailable.
    """
    if not _GEMINI_AVAILABLE:
        return None
    try:
        # If fallback is requested, try to reconfigure
        if use_fallback and _GEMINI_FALLBACK_KEY:
            genai.configure(api_key=_GEMINI_FALLBACK_KEY)
            
        prompt = f"""You are an expert AI text detector. Analyze the following text and determine if it was written by an AI or a human.

Return ONLY a JSON object (no markdown, no code block) with these fields:
- "score": integer 0-100 (0 = definitely human, 100 = definitely AI)
- "verdict": one of "Likely AI-Generated", "Mixed / Uncertain", "Likely Human-Written"
- "explanation": 2-3 sentence explanation of why
- "highlights": list of up to 5 short phrases or patterns that are strong AI indicators (empty list if human)

Text to analyze:
\"\"\"
{text[:3000]}
\"\"\"

Return only valid JSON:"""

        response = _GEMINI_MODEL.generate_content(prompt)
        raw = response.text.strip()
        # Strip markdown code block if present
        if raw.startswith("```"):
            raw = re.sub(r'^```[\w]*\n?', '', raw)
            raw = re.sub(r'\n?```$', '', raw)
        data = json.loads(raw)
        return {
            "score": max(0, min(100, int(data.get("score", 50)))),
            "verdict": data.get("verdict", "Mixed / Uncertain"),
            "explanation": data.get("explanation", ""),
            "highlights": data.get("highlights", [])
        }
    except Exception as e:
        if not use_fallback and _GEMINI_FALLBACK_KEY:
            print(f"Primary Gemini API key failed ({e}), switching to fallback...")
            return call_gemini_api(text, use_fallback=True)
        print(f"Gemini API completely failed: {e}")
        return None


def detect_ai_text(text):
    """
    Combine multiple heuristics for AI detection.
    Returns dict with overall score and breakdowns.
    """
    perplexity = calculate_perplexity_score(text)
    burstiness = calculate_burstiness_score(text)
    vocab = calculate_vocabulary_richness(text)
    repetition = calculate_repetition_score(text)

    # Weighted combination — burstiness and vocab/repetition are strongest signals
    raw = (perplexity * 0.15 +
           burstiness * 0.30 +
           vocab * 0.30 +
           repetition * 0.25)

    # Apply a slight sigmoid curve to push scores toward the extremes
    # This makes the detector more decisive
    normalized = raw / 100.0
    curved = 1 / (1 + math.exp(-8 * (normalized - 0.45)))
    overall = round(curved * 100, 1)

    if overall >= 65:
        verdict = "Likely AI-Generated"
        verdict_color = "red"
    elif overall >= 40:
        verdict = "Mixed / Uncertain"
        verdict_color = "orange"
    else:
        verdict = "Likely Human-Written"
        verdict_color = "green"

    # Per-sentence analysis
    sentences = _sentence_split(text)
    metrics = {"perplexity": perplexity, "burstiness": burstiness,
               "vocabulary": vocab, "repetition": repetition}
    sentence_scores = []
    for sent in sentences[:50]:
        s_score = _sentence_ai_score(sent, metrics)
        sentence_scores.append({
            "text": sent,
            "score": s_score,
            "label": "AI" if s_score >= 60 else "Mixed" if s_score >= 40 else "Human"
        })

    return {
        "overall_score": overall,
        "heuristic_score": overall,
        "verdict": verdict,
        "verdict_color": verdict_color,
        "gemini": None,
        "metrics": {
            "perplexity": perplexity,
            "burstiness": burstiness,
            "vocabulary": vocab,
            "repetition": repetition
        },
        "sentence_analysis": sentence_scores,
        "total_words": len(re.findall(r'\b\w+\b', text)),
        "total_sentences": len(sentences)
    }


# ---------- BEFORE REQUEST HOOK ----------

@app.before_request
def ensure_session_id():
    """Assign a unique session ID to every visitor and record their activity."""
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
        session.permanent = True
    sid = session["sid"]
    try:
        sessions_collection.update_one(
            {"sid": sid},
            {"$set": {"last_activity": datetime.now()}},
            upsert=True
        )
    except Exception:
        pass

# ---------- ROUTES ----------

@app.route("/")
def index():
    try:
        sid = session.get("sid")
        if sid:
            cleanup_session_data(sid)
        session.clear()
    except Exception as e:
        print(f"Error clearing session data: {e}")
    return render_template("index.html")

# ---------- INTERNAL CHECK ----------

@app.route("/internal", methods=["GET", "POST"])
def internal():
    result = None

    if request.method == "POST":
        texts = []
        names = []

        # TEXT INPUT
        pasted_text = request.form.get("text")
        if pasted_text and pasted_text.strip():
            texts.append(preprocess(pasted_text))
            names.append("PASTED_TEXT")

        # FILE INPUT — save to MongoDB
        files = request.files.getlist("file")
        for f in files:
            if f.filename:
                gridfs_id, filename, text = save_file_to_mongo(f, category="internal")
                texts.append(preprocess(text))
                names.append(filename)

        if len(texts) < 2:
            result = "⚠️ Provide at least two inputs (text or files)."
            return render_template("internal.html", result=result)

        sim = compute_similarity_matrix(texts)

        summary = {}
        details = {}

        for i in range(len(names)):
            total = 0
            count = 0
            file_details = []

            for j in range(len(names)):
                if i != j:
                    percent = round(sim[i][j] * 100, 2)
                    total += percent
                    count += 1
                    file_details.append({
                        "file": names[j],
                        "percent": percent
                    })

            # Use max (highest) match — not average — so summary matches detail view
            summary[names[i]] = max((d["percent"] for d in file_details), default=0.0)
            details[names[i]] = file_details

        results_data = {
            "summary": summary,
            "details": details
        }

        # ✅ SAVE TO MONGODB
        save_results_to_mongo(results_data, result_type="internal")

        # 🔴 SAVE TO SESSION (cache)
        session["internal_results"] = results_data

        result = "✅ Analysis completed successfully."

    return render_template("internal.html", result=result)

# ---------- REFERENCE CHECK ----------

@app.route("/reference", methods=["GET", "POST"])
def reference():
    result = None
    matches = []

    if request.method == "POST":
        check_docs = []
        reference_docs = []

        # TEXT INPUT (pasted text)
        pasted_text = request.form.get("text")
        if pasted_text and pasted_text.strip():
            check_docs.append(("PASTED_TEXT", preprocess(pasted_text)))

        # Save check files to MongoDB
        check_files = request.files.getlist("check_files")
        for f in check_files:
            if f.filename:
                gridfs_id, filename, text = save_file_to_mongo(f, category="check")
                check_docs.append((filename, preprocess(text)))

        # Save reference files to MongoDB
        reference_files = request.files.getlist("reference_files")
        for f in reference_files:
            if f.filename:
                gridfs_id, filename, text = save_file_to_mongo(f, category="reference")
                reference_docs.append((filename, preprocess(text)))

        if not check_docs or not reference_docs:
            result = "⚠️ Please upload both checking and reference documents."
        else:
            ref_names = [r[0] for r in reference_docs]
            ref_texts = [r[1] for r in reference_docs]

            result = "🔎 Plagiarism Check Against Reference Files"

            for chk_name, chk_text in check_docs:
                sim = compute_similarity_matrix([chk_text] + ref_texts)
                scores = sim[0][1:]

                for i, score in enumerate(scores):
                    percent = round(score * 100, 2)
                    if percent > 0:
                        color = "red" if percent >= 75 else "orange" if percent >= 40 else "green"
                        matches.append(
                            (f"{percent}% match: {chk_name} ↔ {ref_names[i]}", color)
                        )

    return render_template("reference.html", result=result, matches=matches)

# ---------- AI DETECTION ----------

@app.route("/ai-detect", methods=["GET", "POST"])
def ai_detect():
    result = None

    if request.method == "POST":
        text = ""

        # TEXT INPUT
        pasted_text = request.form.get("text")
        if pasted_text and pasted_text.strip():
            text = pasted_text.strip()

        # FILE INPUT
        f = request.files.get("file")
        if f and f.filename:
            gridfs_id, filename, file_text = save_file_to_mongo(f, category="ai_detect")
            text = file_text

        if not text or len(text.split()) < 20:
            result = {"error": "⚠️ Please provide at least 20 words of text for analysis."}
        else:
            result = detect_ai_text(text)
            # Cache text for async Gemini call
            session["ai_detect_text"] = text[:3000]
            # Save result to MongoDB
            save_results_to_mongo(result, result_type="ai_detect")

    return render_template("ai_detect.html", result=result,
                           gemini_available=_GEMINI_AVAILABLE)

# ---------- ASYNC GEMINI ENDPOINT ----------

@app.route("/ai-detect/gemini-async", methods=["POST"])
def ai_detect_gemini():
    """Called via AJAX after page loads — runs Gemini on cached text."""
    text = session.get("ai_detect_text", "")
    heuristic_score = request.json.get("heuristic_score", 50) if request.is_json else 50
    if not text:
        return {"error": "No text in session"}, 400
    gemini = call_gemini_api(text)
    if not gemini:
        return {"error": "Gemini unavailable"}, 503
    # Blend scores
    final_score = round(gemini["score"] * 0.60 + heuristic_score * 0.40, 1)
    if final_score >= 65:
        verdict = "Likely AI-Generated"
        verdict_color = "red"
    elif final_score >= 40:
        verdict = "Mixed / Uncertain"
        verdict_color = "orange"
    else:
        verdict = "Likely Human-Written"
        verdict_color = "green"
    return {
        "gemini": gemini,
        "final_score": final_score,
        "verdict": verdict,
        "verdict_color": verdict_color
    }

# ---------- OVERALL CHARTS ----------

@app.route("/internal-map")
def internal_map():
    data = session.get("internal_results")
    if not data:
        data = get_latest_results("internal")
    if not data:
        return redirect("/")

    return render_template("internalmap.html", summary=data["summary"])

# ---------- DETAILED CHARTS ----------

@app.route("/internal-detail")
def internal_detail():
    data = session.get("internal_results")
    if not data:
        data = get_latest_results("internal")
    if not data:
        return redirect("/")

    return render_template("internaldetail.html", details=data["details"])

# ---------- PDF REPORT ----------

@app.route("/report")
def report():
    report_type = request.args.get("type", "both")
    data = session.get("internal_results")
    if not data:
        data = get_latest_results("internal")
    if not data:
        return redirect("/")
    return render_template(
        "report.html",
        summary=data["summary"],
        details=data["details"],
        report_type=report_type
    )

# ---------- PDF DOWNLOAD ----------

def _risk_label(pct):
    if pct >= 75: return "High Risk"
    if pct >= 40: return "Medium"
    return "Original"

def _risk_color(pct):
    if pct >= 75: return colors.HexColor('#FEF2F2'), colors.HexColor('#DC2626')
    if pct >= 40: return colors.HexColor('#FFFBEB'), colors.HexColor('#D97706')
    return colors.HexColor('#F0FDF4'), colors.HexColor('#16A34A')

def _heat_color(pct):
    if pct >= 75: return colors.HexColor('#FEE2E2'), colors.HexColor('#B91C1C')
    if pct >= 40: return colors.HexColor('#FEF3C7'), colors.HexColor('#92400E')
    if pct > 0:   return colors.HexColor('#DCFCE7'), colors.HexColor('#15803D')
    return colors.HexColor('#F8FAFC'), colors.HexColor('#94A3B8')

@app.route("/download-report")
def download_report():
    report_type = request.args.get("type", "both")
    data = session.get("internal_results")
    if not data:
        data = get_latest_results("internal")
    if not data:
        return redirect("/")

    summary = data["summary"]
    details = data["details"]

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=1.8*cm, rightMargin=1.8*cm,
        topMargin=1.8*cm, bottomMargin=1.8*cm
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle('h1', fontSize=18, fontName='Helvetica-Bold', spaceAfter=4,
                        textColor=colors.HexColor('#1E293B'))
    h2 = ParagraphStyle('h2', fontSize=12, fontName='Helvetica-Bold', spaceAfter=8,
                        spaceBefore=14, textColor=colors.HexColor('#4F46E5'))
    normal = ParagraphStyle('norm', fontSize=8, fontName='Helvetica',
                            textColor=colors.HexColor('#64748B'), spaceAfter=12)
    small = ParagraphStyle('small', fontSize=7, fontName='Helvetica',
                           textColor=colors.HexColor('#94A3B8'))

    story = []

    # ── Title ──
    story.append(Paragraph("Plagiarism Analysis Report", h1))
    type_label = {"summary": "Summary Report", "detailed": "Detailed Report", "both": "Full Report"}
    story.append(Paragraph(
        f"Generated by PlagiaCheck &nbsp;|&nbsp; {datetime.now().strftime('%d %b %Y, %I:%M %p')} &nbsp;|&nbsp; {type_label.get(report_type, 'Report')}",
        normal
    ))
    story.append(HRFlowable(width='100%', thickness=1.5, color=colors.HexColor('#E2E8F0'), spaceAfter=14))

    page_w = A4[0] - 3.6*cm  # usable width

    # ── SUMMARY SECTION ──
    if report_type in ('summary', 'both'):
        story.append(Paragraph("Similarity Summary", h2))
        story.append(Paragraph("Average similarity of each document compared with all other uploaded files, sorted by highest risk.", normal))

        sorted_summary = sorted(summary.items(), key=lambda x: x[1], reverse=True)
        tdata = [["#", "File Name", "Avg Similarity", "Risk Level"]]
        for i, (fname, pct) in enumerate(sorted_summary, 1):
            bg, fg = _risk_color(pct)
            tdata.append([str(i), fname, f"{pct}%", _risk_label(pct)])

        col_w = [0.7*cm, page_w-5.5*cm, 2.5*cm, 2.3*cm]
        t = Table(tdata, colWidths=col_w, repeatRows=1)
        ts = [
            ('BACKGROUND',   (0,0), (-1,0), colors.HexColor('#F8FAFC')),
            ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',     (0,0), (-1,0), 8),
            ('TEXTCOLOR',    (0,0), (-1,0), colors.HexColor('#64748B')),
            ('BOTTOMPADDING',(0,0), (-1,0), 8),
            ('TOPPADDING',   (0,0), (-1,0), 8),
            ('FONTNAME',     (0,1), (-1,-1), 'Helvetica'),
            ('FONTSIZE',     (0,1), (-1,-1), 8),
            ('TEXTCOLOR',    (0,1), ( 1,-1), colors.HexColor('#1E293B')),
            ('BOTTOMPADDING',(0,1), (-1,-1), 7),
            ('TOPPADDING',   (0,1), (-1,-1), 7),
            ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
            ('GRID',         (0,0), (-1,-1), 0.4, colors.HexColor('#E2E8F0')),
            ('ALIGN',        (0,0), (-1,-1), 'LEFT'),
            ('ALIGN',        (2,0), (3,-1), 'CENTER'),
            ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
        ]
        for i, (fname, pct) in enumerate(sorted_summary, 1):
            bg, fg = _risk_color(pct)
            ts.append(('BACKGROUND', (2,i), (2,i), colors.HexColor('#F1F5F9')))
            ts.append(('TEXTCOLOR',  (2,i), (2,i), fg))
            ts.append(('FONTNAME',   (2,i), (2,i), 'Helvetica-Bold'))
            ts.append(('BACKGROUND', (3,i), (3,i), bg))
            ts.append(('TEXTCOLOR',  (3,i), (3,i), fg))
            ts.append(('FONTNAME',   (3,i), (3,i), 'Helvetica-Bold'))
        t.setStyle(TableStyle(ts))
        story.append(t)
        story.append(Spacer(1, 10))

    # ── DETAILED SECTION ──
    if report_type in ('detailed', 'both'):
        if report_type == 'both':
            story.append(PageBreak())

        story.append(Paragraph("Similarity Heatmap", h2))
        story.append(Paragraph("Each cell shows similarity between two documents. Colours: red = high risk, amber = medium, green = low.", normal))

        files = list(details.keys())
        # Build score lookup
        score_map = {}
        for rowf in files:
            for item in details[rowf]:
                score_map[(rowf, item['file'])] = item['percent']

        # Heatmap table
        short = [f[:9]+'…' if len(f)>10 else f for f in files]
        hdata = [[''] + short]
        n = len(files)
        cell_w = min(1.6*cm, (page_w - 1.8*cm) / max(n, 1))
        col_ws = [1.8*cm] + [cell_w]*n

        for ri, rowf in enumerate(files):
            row = [short[ri]]
            for ci, colf in enumerate(files):
                if rowf == colf:
                    row.append('-')
                else:
                    row.append(f"{score_map.get((rowf,colf),0)}%")
            hdata.append(row)

        ht = Table(hdata, colWidths=col_ws, repeatRows=1)
        hts = [
            ('FONTSIZE',     (0,0), (-1,-1), 6),
            ('FONTNAME',     (0,0), (-1,-1), 'Helvetica'),
            ('FONTNAME',     (0,0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME',     (0,0), ( 0,-1), 'Helvetica-Bold'),
            ('BACKGROUND',   (0,0), (-1, 0), colors.HexColor('#F8FAFC')),
            ('BACKGROUND',   (0,0), ( 0,-1), colors.HexColor('#F8FAFC')),
            ('TEXTCOLOR',    (0,0), (-1, 0), colors.HexColor('#64748B')),
            ('TEXTCOLOR',    (0,0), ( 0,-1), colors.HexColor('#64748B')),
            ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
            ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING',(0,0), (-1,-1), 4),
            ('TOPPADDING',   (0,0), (-1,-1), 4),
            ('GRID',         (0,0), (-1,-1), 0.3, colors.HexColor('#E2E8F0')),
        ]
        for ri, rowf in enumerate(files):
            for ci, colf in enumerate(files):
                if rowf != colf:
                    pct = score_map.get((rowf, colf), 0)
                    bg, fg = _heat_color(pct)
                    hts.append(('BACKGROUND', (ci+1, ri+1), (ci+1, ri+1), bg))
                    hts.append(('TEXTCOLOR',  (ci+1, ri+1), (ci+1, ri+1), fg))
        ht.setStyle(TableStyle(hts))
        story.append(ht)
        story.append(Spacer(1, 14))

        # Per-file match breakdown
        story.append(Paragraph("Per-File Match Breakdown", h2))
        story.append(Paragraph("Top 5 most similar documents for each file, sorted by similarity.", normal))

        for fname, comps in details.items():
            sorted_comps = sorted(comps, key=lambda x: x['percent'], reverse=True)
            max_pct = sorted_comps[0]['percent'] if sorted_comps else 0
            bg_h, fg_h = _risk_color(max_pct)

            fdata = [[fname, _risk_label(max_pct)]]
            fts = [
                ('BACKGROUND',   (0,0), (-1,0), colors.HexColor('#EEF2FF')),
                ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
                ('FONTSIZE',     (0,0), (-1,0), 8),
                ('TEXTCOLOR',    (0,0), (0,0),  colors.HexColor('#1E293B')),
                ('TEXTCOLOR',    (1,0), (1,0),  fg_h),
                ('ALIGN',        (1,0), (1,-1), 'RIGHT'),
                ('GRID',         (0,0), (-1,-1), 0.3, colors.HexColor('#E2E8F0')),
                ('BOTTOMPADDING',(0,0), (-1,-1), 5),
                ('TOPPADDING',   (0,0), (-1,-1), 5),
                ('FONTSIZE',     (0,1), (-1,-1), 7.5),
                ('FONTNAME',     (0,1), (-1,-1), 'Helvetica'),
                ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
            ]
            for j, comp in enumerate(sorted_comps[:5], 1):
                _, fg_c = _risk_color(comp['percent'])
                fdata.append([comp['file'], f"{comp['percent']}%"])
                fts.append(('TEXTCOLOR', (1,j), (1,j), fg_c))
                fts.append(('FONTNAME',  (1,j), (1,j), 'Helvetica-Bold'))

            ft = Table(fdata, colWidths=[page_w-2.5*cm, 2.5*cm])
            ft.setStyle(TableStyle(fts))
            story.append(ft)
            story.append(Spacer(1, 8))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    filename = f"plagiarism_{report_type}_report.pdf"
    return Response(
        pdf_bytes,
        mimetype='application/pdf',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'}
    )

# ---------- RESET ----------

@app.route("/reset", methods=["POST"])
def reset():
    sid = session.get("sid")
    if sid:
        cleanup_session_data(sid)
    session.pop("internal_results", None)
    return redirect("/")

# ---------- RUN ----------

def get_local_ip():
    """Get the local IP address of this machine."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

if __name__ == "__main__":
    import subprocess, signal, sys

    print("\n" + "=" * 50)
    print("       🚀 PlagiaCheck - Hosting Options")
    print("=" * 50)
    print("  1. 📶 WiFi Only    (Same network access)")
    print("  2. 🌍 Cloudflare   (Anyone, anywhere)")
    print("=" * 50)

    choice = input("\n  Enter choice (1 or 2): ").strip()

    local_ip = get_local_ip()
    tunnel_process = None

    if choice == "2":
        print("\n  ⏳ Starting Cloudflare Tunnel...")

        # Find cloudflared executable robustly
        cloudflared_path = None

        # Method 1: Use where.exe (works even if Python PATH differs)
        try:
            result = subprocess.run(
                ["where.exe", "cloudflared"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                cloudflared_path = result.stdout.strip().split('\n')[0].strip()
        except Exception:
            pass

        # Method 2: Check known install locations
        if not cloudflared_path:
            import shutil
            cloudflared_path = shutil.which("cloudflared")

        if not cloudflared_path:
            for path in [
                r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
                r"C:\Program Files\cloudflared\cloudflared.exe",
                os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Links\cloudflared.exe"),
                os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Packages\Cloudflare.cloudflared_Microsoft.Winget.Source_8wekyb3d8bbwe\cloudflared.exe"),
            ]:
                if os.path.isfile(path):
                    cloudflared_path = path
                    break

        if not cloudflared_path:
            print("\n  ❌ cloudflared not found! Install it first:")
            print("     winget install Cloudflare.cloudflared")
            print("  Falling back to WiFi-only mode...\n")
            choice = "1"
        else:
            try:
                tunnel_process = subprocess.Popen(
                    [cloudflared_path, "tunnel", "--url", "http://localhost:5000"],
                    stderr=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True
                )
                # Read stderr lines to find the tunnel URL
                import time
                tunnel_url = None
                deadline = time.time() + 20
                while time.time() < deadline:
                    line = tunnel_process.stderr.readline()
                    if "trycloudflare.com" in line:
                        import re as _re
                        match = _re.search(r'(https://[\w-]+\.trycloudflare\.com)', line)
                        if match:
                            tunnel_url = match.group(1)
                            break

                print("\n" + "=" * 50)
                print("  ✅ App is LIVE!")
                print("=" * 50)
                print(f"  📶 WiFi  :  http://{local_ip}:5000")
                if tunnel_url:
                    print(f"  🌍 Public:  {tunnel_url}")
                else:
                    print("  🌍 Public:  (check terminal — URL loading...)")
                print("=" * 50)
                print("  Press Ctrl+C to stop everything\n")

            except Exception as e:
                print(f"\n  ❌ Cloudflare Tunnel error: {e}")
                print("  Falling back to WiFi-only mode...\n")
                choice = "1"

    if choice != "2":
        print("\n" + "=" * 50)
        print("  ✅ App is LIVE on WiFi!")
        print("=" * 50)
        print(f"  📶 Access:  http://{local_ip}:5000")
        print("=" * 50)
        print("  Press Ctrl+C to stop\n")

    def cleanup(sig=None, frame=None):
        if tunnel_process:
            print("\n  🛑 Stopping Cloudflare Tunnel...")
            tunnel_process.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    try:
        app.run(host='0.0.0.0', port=5000, debug=False)
    finally:
        cleanup()

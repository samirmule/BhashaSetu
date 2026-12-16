
import os
import io
import re
import math

import numpy as np
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Load multilingual embedding model
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

model = None
client = None


# Load Gemini API key from local .env or Streamlit Cloud secrets
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(PROJECT_DIR, ".env"), override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    try:
        import streamlit as st
        GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        GEMINI_API_KEY = None


def get_gemini_client():
    global client

    if client is None:
        if not GEMINI_API_KEY:
            raise ValueError("Gemini API key not configured.")

        client = genai.Client(api_key=GEMINI_API_KEY)

    return client


def get_model():
    global model

    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    return model


def extract_pdf_text(pdf_file):
    """Extract text from every PDF page."""

    reader = PdfReader(io.BytesIO(pdf_file))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text,
                "page": page_number
            })

    return documents


def create_chunks(pages, chunk_size=240, overlap=60):
    """Split page text into smaller overlapping chunks."""

    chunks = []

    for page in pages:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if end == len(words):
                break

            start = end - overlap

    return chunks


def create_embeddings(chunks):
    """Convert document chunks into numerical vectors."""

    if not chunks:
        return np.array([])

    encoder = get_model()
    texts = [chunk["text"] for chunk in chunks]

    embeddings = encoder.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embeddings)





def search_documents(query, chunks, embeddings, top_k=5):
    """Hybrid search with a semantic relevance gate."""

    if not chunks or len(embeddings) == 0:
        return []

    # 1. Semantic search
    encoder = get_model()

    query_embedding = encoder.encode(
        [query],
        normalize_embeddings=True
    )

    semantic_scores = np.dot(
        embeddings,
        query_embedding[0]
    )

    # 2. Reject queries with no sufficiently relevant document match.
    # Provisional threshold: validate with additional test questions.
    max_semantic_score = float(np.max(semantic_scores))

    if max_semantic_score < 0.25:
        return []

    # 3. Prepare query keywords
    stopwords = {
        "who", "is", "what", "when", "where", "why", "which",
        "how", "the", "a", "an", "to", "of", "in", "on",
        "for", "and", "or", "do", "does", "did", "was",
        "were", "are", "am", "can", "could", "would",
        "should", "me", "my", "i", "you", "your", "please"
    }

    query_words = re.findall(
        r"\b[a-zA-Z]+\b",
        query.lower()
    )

    query_words = [
        word for word in query_words
        if word not in stopwords
    ]

    expanded_words = set(query_words)

    # 4. Expand application-related questions
    application_terms = {
        "application", "procedure", "apply", "applying",
        "online", "email", "submit", "submission",
        "documents", "cv", "resume", "noc",
        "sponsorship", "forwarding", "how", "to"
    }

    if any(word in query_words for word in [
        "application", "procedure", "apply", "applying"
    ]):
        expanded_words.update(application_terms)

    # 5. Calculate BM25 keyword scores
    tokenized_docs = [
        re.findall(r"\b[a-zA-Z]+\b", chunk["text"].lower())
        for chunk in chunks
    ]

    total_docs = len(tokenized_docs)

    avg_length = (
        sum(len(doc) for doc in tokenized_docs) / total_docs
        if total_docs else 1
    )

    document_frequency = {}

    for word in expanded_words:
        document_frequency[word] = sum(
            1 for doc in tokenized_docs if word in doc
        )

    keyword_scores = []

    k1 = 1.5
    b = 0.75

    for doc in tokenized_docs:
        doc_length = len(doc)
        score = 0

        for word in expanded_words:
            frequency = doc.count(word)

            if frequency == 0:
                continue

            df = document_frequency[word]

            idf = math.log(
                1 + (total_docs - df + 0.5) / (df + 0.5)
            )

            denominator = frequency + k1 * (
                1 - b + b * doc_length / avg_length
            )

            score += idf * (
                frequency * (k1 + 1) / denominator
            )

        keyword_scores.append(score)

    keyword_scores = np.array(keyword_scores)

    # 6. Normalize keyword scores
    max_keyword = keyword_scores.max()

    if max_keyword > 0:
        keyword_scores = keyword_scores / max_keyword

    # 7. Combine semantic and keyword scores
    final_scores = (
        0.55 * semantic_scores +
        0.45 * keyword_scores
    )

    # 8. Boost explicit application headings
    if any(word in query_words for word in [
        "application", "procedure", "apply", "applying"
    ]):
        for index, chunk in enumerate(chunks):
            text = chunk["text"].lower()

            if "how to apply" in text:
                final_scores[index] += 0.15

    # 9. Return the highest-ranked chunks
    top_indices = np.argsort(final_scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "filename": chunks[index].get(
                "filename", "Uploaded PDF"
            ),
            "score": float(final_scores[index]),
            "semantic_score": float(semantic_scores[index]),
            "keyword_score": float(keyword_scores[index])
        })

    return results







def generate_answer(
    query,
    search_results,
    language="English",
    chat_history=None
):
    """Generate grounded answers in the user's selected language."""

    language_rules = {
        "English": """
Respond entirely in English.
Do not use Hindi or Marathi sentences.
""",
        "Hindi": """
उत्तर पूरी तरह हिंदी भाषा में दें।
मराठी या अंग्रेज़ी के वाक्यों का उपयोग न करें।
""",
        "Marathi": """
उत्तर पूर्णपणे मराठी भाषेत द्या.
हिंदी भाषेतील वाक्ये किंवा अभिवादन वापरू नका.
इंग्रजी किंवा हिंदीमध्ये उत्तर देऊ नका.
मराठी देवनागरी लिपी वापरा.
"""
    }

    selected_language_rules = language_rules.get(
        language,
        language_rules["English"]
    )

    if not search_results:
        fallback_messages = {
            "English": "No relevant information found in the uploaded documents.",
            "Hindi": "अपलोड किए गए दस्तावेज़ों में कोई संबंधित जानकारी नहीं मिली।",
            "Marathi": "अपलोड केलेल्या दस्तऐवजांमध्ये संबंधित माहिती आढळली नाही."
        }

        return fallback_messages.get(
            language,
            fallback_messages["English"]
        )

    context = ""

    for i, result in enumerate(search_results, start=1):
        filename = result.get("filename", "Uploaded PDF")

        context += (
            f"\nSource {i} "
            f"(Document: {filename}, Page: {result['page']}):\n"
            f"{result['text']}\n"
        )

    history_text = ""

    if chat_history:
        for message in chat_history[-6:]:
            history_text += (
                f"\n{message['role'].upper()}: "
                f"{message['content']}\n"
            )

    prompt = f"""
You are BhashaSetu, a multilingual government information assistant.

YOUR MOST IMPORTANT LANGUAGE REQUIREMENT:

The user's selected response language is: {language}

{selected_language_rules}

STRICT LANGUAGE RULES:
1. Every sentence, greeting, heading, explanation and conclusion
   must be written in the selected language.
2. Never switch to another language during the answer.
3. Do not copy sentences from the document context in a different language.
   Translate relevant information into the selected language.
4. Do not begin with a greeting unless necessary.
5. Preserve official names, organization names, acronyms,
   email addresses, dates and technical terms where appropriate.
6. Before finalizing, check that the entire answer follows
   the selected language.

DOCUMENT-GROUNDING RULES:

1. Answer using ONLY the provided document context.
2. Extract all relevant information from the context.
3. Do not skip important conditions, exceptions or requirements.
4. For procedures, explain the steps in the correct order.
5. For eligibility, include all relevant eligibility conditions.
6. Include documents, deadlines and submission methods when available.
7. Do not invent information or assume missing steps.
8. If the context provides only partial information,
   clearly explain what is available and what is missing.
9. Use conversation history only to understand follow-up questions.
10. Include document names and PDF page numbers for relevant claims.

APPLICATION-PROCEDURE RULES:

- Include every relevant application step.
- Include sponsorship and NOC requirements.
- Explain requirements for currently enrolled and passed-out students
  separately when the context provides this distinction.
- Do not confuse an internship application with a PPO process.

CONVERSATION HISTORY:
{history_text}

DOCUMENT CONTEXT:
{context}

CURRENT USER QUESTION:
{query}

Write the complete answer in {language} only.
"""

    gemini = get_gemini_client()

    response = gemini.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text or "Unable to generate an answer."

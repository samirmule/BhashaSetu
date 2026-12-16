
import streamlit as st
import textwrap

from rag_engine import (
    extract_pdf_text,
    create_chunks,
    create_embeddings,
    search_documents,
    generate_answer
)

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="BhashaSetu | AI Government Assistant",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# HTML HELPER
# =====================================================

def render_html(content):
    """Render HTML without displaying it as code."""
    content = textwrap.dedent(content).strip()

    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)


# =====================================================
# PREMIUM UI STYLES
# =====================================================

st.markdown("""
<style>

/* ---------- GLOBAL ---------- */

.stApp {
    background:
        radial-gradient(circle at 85% 5%, rgba(24, 164, 177, 0.07), transparent 25%),
        #f4f7fb;
    color: #172b4d;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* ---------- SIDEBAR ---------- */

section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e7edf5;
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #142b49;
}

.sidebar-brand {
    font-size: 24px;
    font-weight: 800;
    color: #142b49;
    letter-spacing: -0.8px;
}

.sidebar-caption {
    color: #8290a3;
    font-size: 13px;
    margin-top: 5px;
}

/* ---------- HERO ---------- */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #101f42 0%, #123e60 55%, #087f8c 100%);
    padding: 42px 44px;
    border-radius: 24px;
    margin-bottom: 28px;
    box-shadow: 0 18px 45px rgba(16, 43, 80, 0.17);
}

.hero::before {
    content: "";
    position: absolute;
    width: 310px;
    height: 310px;
    right: -75px;
    top: -155px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.13);
    box-shadow:
        0 0 0 30px rgba(255,255,255,0.025),
        0 0 0 65px rgba(255,255,255,0.02);
}

.hero::after {
    content: "";
    position: absolute;
    width: 170px;
    height: 170px;
    right: 125px;
    bottom: -120px;
    border-radius: 50%;
    background: rgba(40, 220, 205, 0.12);
    filter: blur(8px);
}

.hero-content {
    position: relative;
    z-index: 2;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.19);
    color: #c9fbf5;
    padding: 8px 15px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 1.1px;
    margin-bottom: 20px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 46px;
    font-weight: 850;
    letter-spacing: -1.8px;
    line-height: 1.1;
    margin: 0;
}

.hero h1 span {
    color: #5ce1d2;
}

.hero p {
    color: #d4e6f2;
    font-size: 16px;
    line-height: 1.8;
    max-width: 650px;
    margin-top: 15px;
    margin-bottom: 22px;
}

.hero-bottom {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.hero-pill {
    color: #e7f7fb;
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 9px;
    padding: 8px 12px;
    font-size: 12px;
}

/* ---------- METRIC CARDS ---------- */

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e7edf5;
    border-radius: 17px;
    padding: 19px 21px;
    box-shadow: 0 7px 22px rgba(20, 43, 73, 0.045);
    transition: all 0.25s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 13px 28px rgba(20, 43, 73, 0.09);
    border-color: #b9e7e4;
}

div[data-testid="stMetricLabel"] {
    color: #77869a;
    font-size: 13px;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #087e8b;
    font-size: 32px;
    font-weight: 800;
}

/* ---------- SECTION HEADINGS ---------- */

.section-heading {
    color: #142b49;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin-bottom: 5px;
}

.section-description {
    color: #8290a3;
    font-size: 14px;
    margin-bottom: 18px;
}

/* ---------- QUESTION CARD ---------- */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border: 1px solid #e5ebf3;
    border-radius: 18px;
    box-shadow: 0 8px 25px rgba(20, 43, 73, 0.035);
}

/* ---------- INPUTS ---------- */

.stTextArea textarea,
.stTextInput input {
    background: #fbfcfe !important;
    color: #172b4d !important;
    border: 1px solid #dce5ef !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: #16a6a4 !important;
    box-shadow: 0 0 0 2px rgba(22,166,164,0.10) !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #fbfcfe;
    border-radius: 11px;
    border-color: #dce5ef;
}

/* ---------- BUTTONS ---------- */

.stButton > button {
    border-radius: 11px;
    min-height: 44px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #087e8b, #12a99e);
    border: none;
    color: #ffffff;
    box-shadow: 0 5px 14px rgba(8,126,139,0.18);
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(110deg, #066b79, #078e88);
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(8,126,139,0.24);
}

.stButton > button:not([kind="primary"]):hover {
    border-color: #0c9296;
    color: #087e8b;
}

/* ---------- CHAT ---------- */

div[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e6edf4;
    border-radius: 17px;
    padding: 18px;
    margin-bottom: 14px;
    box-shadow: 0 5px 17px rgba(20,43,73,0.035);
}

/* ---------- EXPANDERS ---------- */

.streamlit-expanderHeader {
    color: #087e8b;
    font-weight: 700;
}

/* ---------- EMPTY STATE ---------- */

.empty-state {
    text-align: center;
    padding: 36px 20px;
    background: linear-gradient(145deg, #ffffff, #f4fbfc);
    border: 1px dashed #cbdde8;
    border-radius: 18px;
    margin-top: 10px;
}

.empty-icon {
    font-size: 43px;
    margin-bottom: 12px;
}

.empty-state h3 {
    color: #142b49;
    font-size: 20px;
    font-weight: 800;
    margin-bottom: 8px;
}

.empty-state p {
    color: #8290a3;
    font-size: 14px;
    margin: 0;
}

/* ---------- FOOTER ---------- */

.custom-footer {
    text-align: center;
    padding: 27px 15px 10px;
    color: #8290a3;
    font-size: 12px;
    line-height: 2;
}

.custom-footer strong {
    color: #087e8b;
    font-size: 15px;
}

/* ---------- STATUS ---------- */

.status-note {
    background: #eaf8f6;
    border: 1px solid #c9ece7;
    color: #08766f;
    padding: 11px 14px;
    border-radius: 10px;
    font-size: 13px;
    margin: 12px 0;
}

/* ---------- RESPONSIVE ---------- */

@media (max-width: 768px) {
    .hero {
        padding: 28px 23px;
        border-radius: 18px;
    }

    .hero h1 {
        font-size: 34px;
    }

    .hero p {
        font-size: 14px;
    }

    .block-container {
        padding-top: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

defaults = {
    "chunks": [],
    "embeddings": None,
    "filenames": [],
    "chat_history": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# SIDEBAR - DOCUMENT MANAGEMENT
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">🌐 BhashaSetu</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">Government Document Intelligence</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📄 Upload Documents")

    st.caption(
        "Upload official government PDFs to create your searchable knowledge base."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple government PDF documents."
    )

    if uploaded_files:

        st.info(f"📁 {len(uploaded_files)} PDF(s) selected")

        if st.button(
            "⚡ Process Documents",
            type="primary",
            use_container_width=True
        ):

            all_chunks = []
            processed_filenames = []

            try:

                progress = st.progress(0)

                with st.spinner("Preparing your knowledge base..."):

                    for index, uploaded_file in enumerate(uploaded_files):

                        pages = extract_pdf_text(
                            uploaded_file.getvalue()
                        )

                        document_chunks = create_chunks(pages)

                        if not document_chunks:

                            st.warning(
                                f"No readable text found in {uploaded_file.name}"
                            )

                            progress.progress(
                                (index + 1) / len(uploaded_files)
                            )

                            continue

                        for chunk in document_chunks:
                            chunk["filename"] = uploaded_file.name

                        all_chunks.extend(document_chunks)

                        processed_filenames.append(
                            uploaded_file.name
                        )

                        progress.progress(
                            (index + 1) / len(uploaded_files)
                        )

                    if not all_chunks:

                        st.error(
                            "No readable text found in the selected PDFs."
                        )

                    else:

                        embeddings = create_embeddings(all_chunks)

                        st.session_state.chunks = all_chunks
                        st.session_state.embeddings = embeddings
                        st.session_state.filenames = processed_filenames
                        st.session_state.chat_history = []

                        st.success("Knowledge base created successfully!")

                        st.rerun()

            except Exception as e:

                st.error(f"Document processing failed: {e}")

    st.divider()

    st.markdown("### 📚 Knowledge Base")

    if st.session_state.filenames:

        st.success("Knowledge base ready")

        st.metric(
            "Documents loaded",
            len(st.session_state.filenames)
        )

        st.metric(
            "Knowledge chunks",
            len(st.session_state.chunks)
        )

        st.markdown("**Processed files**")

        for filename in st.session_state.filenames:
            st.markdown(f"📄 `{filename}`")

    else:

        st.info("No documents loaded yet.")

        st.caption(
            "Upload and process PDFs to start asking questions."
        )

    st.divider()

    st.markdown("### ✨ About BhashaSetu")

    st.caption(
        "BhashaSetu uses multilingual AI, semantic search and "
        "Retrieval-Augmented Generation (RAG) to provide answers "
        "from government documents."
    )

    st.caption("Built with Streamlit • Python • Google Gemini")


# =====================================================
# HERO HEADER
# =====================================================

render_html("""
<div class="hero">
    <div class="hero-content">
        <div class="hero-tag">
            ✦ AI-POWERED GOVERNMENT INFORMATION ASSISTANT
        </div>

        <h1>🌐 Bhasha<span>Setu</span></h1>

        <p>
            Breaking language barriers in government information.
            Upload official documents, ask questions, and get
            clear AI-powered answers in your preferred language.
        </p>

        <div class="hero-bottom">
            <span class="hero-pill">✦ Multilingual AI</span>
            <span class="hero-pill">⌕ Smart Document Search</span>
            <span class="hero-pill">◈ Trusted Sources</span>
        </div>
    </div>
</div>
""")


# =====================================================
# DASHBOARD METRICS
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="📄 Documents",
        value=len(st.session_state.filenames)
    )

with col2:
    st.metric(
        label="🧩 Knowledge Chunks",
        value=len(st.session_state.chunks)
    )

with col3:
    st.metric(
        label="💬 Messages",
        value=len(st.session_state.chat_history)
    )


st.write("")


# =====================================================
# QUESTION SECTION
# =====================================================

st.markdown(
    '<div class="section-heading">💬 Ask BhashaSetu</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Your AI assistant for understanding government documents. '
    'Ask in your preferred language and get document-based answers.'
    '</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    language = st.selectbox(
        "🌍 Preferred answer language",
        ["English", "Hindi", "Marathi"]
    )

    question = st.text_area(
        "What would you like to know?",
        placeholder=(
            "Example: What is the application procedure "
            "for the UIDAI internship?"
        ),
        height=110
    )

    button_col1, button_col2 = st.columns([3, 1])

    with button_col1:

        generate_clicked = st.button(
            "✨ Generate AI Answer",
            type="primary",
            use_container_width=True
        )

    with button_col2:

        clear_clicked = st.button(
            "🗑️ Clear Chat",
            use_container_width=True
        )


# =====================================================
# CLEAR CHAT
# =====================================================

if clear_clicked:

    st.session_state.chat_history = []

    st.rerun()


# =====================================================
# RAG + GEMINI ANSWER GENERATION
# =====================================================

if generate_clicked:

    if not question.strip():

        st.warning("Please enter a question first.")

    elif st.session_state.embeddings is None:

        st.warning(
            "Please upload and process government PDF documents first."
        )

    else:

        previous_history = st.session_state.chat_history.copy()

        with st.spinner(
            "🔍 Searching documents and generating your answer..."
        ):

            try:

                # Prepare contextual retrieval query

                recent_history = previous_history[-6:]

                history_context = ""

                for message in recent_history:

                    if message["role"] == "user":

                        history_context += (
                            "\nPrevious question: "
                            + message["content"]
                        )

                    elif message["role"] == "assistant":

                        history_context += (
                            "\nPrevious answer: "
                            + message["content"][:500]
                        )

                retrieval_query = (
                    history_context
                    + "\nCurrent question: "
                    + question
                )

                # Search uploaded documents

                results = search_documents(
                    retrieval_query,
                    st.session_state.chunks,
                    st.session_state.embeddings,
                    top_k=3
                )

                # Generate grounded answer

                answer = generate_answer(
                    question,
                    results,
                    language,
                    chat_history=previous_history
                )

                # Save conversation

                st.session_state.chat_history.append({
                    "role": "user",
                    "content": question
                })

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": results
                })

                st.rerun()

            except Exception as e:

                st.error(
                    f"Unable to generate answer: {e}"
                )


# =====================================================
# CONVERSATION HISTORY
# =====================================================

st.write("")

st.markdown(
    '<div class="section-heading">🗨️ Conversation History</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Your questions and AI-generated responses appear here.'
    '</div>',
    unsafe_allow_html=True
)

if st.session_state.chat_history:

    for message in st.session_state.chat_history:

        if message["role"] == "user":

            with st.chat_message("user"):

                st.markdown(message["content"])

        elif message["role"] == "assistant":

            with st.chat_message("assistant"):

                st.markdown(message["content"])

                sources = message.get("sources", [])

                if sources:

                    with st.expander(
                        f"📚 View Source References ({len(sources)})"
                    ):

                        for i, result in enumerate(sources, start=1):

                            filename = result.get(
                                "filename",
                                "Uploaded PDF"
                            )

                            st.markdown(
                                f"**Source {i} · {filename} · "
                                f"Page {result['page']}**"
                            )

                            st.write(result["text"])

                            st.caption(
                                f"Retrieval Score: {result['score']:.3f}"
                                f"Semantic: {result['semantic_score']:.3f} | "
                                f"Keyword: {result['keyword_score']:.3f}"
                            )

                            if i < len(sources):
                                st.divider()

    st.info(
        "BhashaSetu generates answers using retrieved document "
        "information. Please verify important government information "
        "against the original documents."
    )

else:

    render_html("""
    <div class="empty-state">
        <div class="empty-icon">💡</div>
        <h3>Your conversation starts here</h3>
        <p>
            Upload government documents, enter your question,
            and let BhashaSetu find the information for you.
        </p>
    </div>
    """)


# =====================================================
# FOOTER
# =====================================================

render_html("""
<div class="custom-footer">
    <strong>🌐 BhashaSetu</strong><br>
    Multilingual AI Assistant for Government Services<br>
    Powered by Retrieval-Augmented Generation (RAG) and Google Gemini<br>
    Developed by <strong>Samir Mule</strong><br>
    © 2026 BhashaSetu · Built with Streamlit
</div>
""")
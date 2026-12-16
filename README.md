# 🌐 BhashaSetu
### Multilingual AI Assistant for Government Services

BhashaSetu is an AI-powered document assistant that helps users understand government documents in their preferred language. It uses Retrieval-Augmented Generation (RAG), multilingual semantic search, and Google Gemini to generate answers grounded in uploaded PDF documents.

Live Demo

Try BhashaSetu here:

https://bhashasetu-ai.streamlit.app

## ✨ Features

- **PDF Document Upload:** Upload government documents in PDF format.
- **Multilingual Support:** Ask questions and receive answers in your preferred language.
- **Semantic Search:** Find relevant information using multilingual sentence embeddings.
- **AI-Powered Answers:** Generate contextual answers using Google Gemini.
- **Source References:** Display relevant document sources and page references.
- **Context-Aware Responses:** Avoid generating unsupported answers when relevant information is not found.
- **Interactive Interface:** Simple and user-friendly Streamlit interface.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Sentence Transformers | Multilingual text embeddings |
| Google Gemini API | AI-powered answer generation |
| PyPDF | PDF text extraction |
| NumPy | Numerical and embedding operations |
| Python Dotenv | Environment variable management |

## ⚙️ How It Works

1. **Upload:** The user uploads a PDF document.
2. **Text Extraction:** PyPDF extracts text from the document.
3. **Chunking:** Extracted text is divided into smaller chunks.
4. **Embedding Generation:** Sentence Transformers converts chunks into numerical embeddings.
5. **Semantic Retrieval:** Relevant chunks are retrieved based on the user's question.
6. **Answer Generation:** Google Gemini generates an answer using the retrieved context.
7. **Source Display:** Relevant document references are shown with the answer.

## 🏗️ Project Structure


BhashaSetu/
│
├── app.py              # Streamlit application
├── rag_engine.py       # RAG pipeline and Gemini integration
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment configuration
├── .gitignore          # Git ignored files
└── documents/          # Uploaded document storage (if configured)


## 🚀 Getting Started

### 1. Clone the Repository


git clone https://github.com/samirmule/BhashaSetu.git
cd BhashaSetu


### 2. Create a Virtual Environment


python -m venv .venv


Activate it on Windows:

powershell
.venv\Scripts\Activate.ps1


### 3. Install Dependencies

bash
pip install -r requirements.txt


### 4. Configure Gemini API Key

Create a .env file in the project root:

env
GEMINI_API_KEY=your_gemini_api_key


Get your API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your actual .env file or API key to GitHub.

### 5. Run the Application

bash
streamlit run app.py


The application will open in your browser.

## 🔐 Security

- API keys are stored using environment variables or Streamlit Cloud Secrets.
- Sensitive configuration files are excluded from Git using `.gitignore`.
- Users should never share their API keys publicly.

## 🌍 Deployment

BhashaSetu is deployed using **Streamlit Community Cloud**.

The application uses Streamlit Secrets to securely configure the Gemini API key in the deployed environment.

## 👨‍💻 Developer

**Samir Mule**

Final-Year B.Tech Information Technology Student

- GitHub: [@samirmule](https://github.com/samirmule)
- Project Repository: [BhashaSetu](https://github.com/samirmule/BhashaSetu)

---

*Built with ❤️ using Python, Streamlit, Retrieval-Augmented Generation (RAG), and Google Gemini.*
# 🧠 DocuMind AI – Intelligent PDF Document Assistant

**DocuMind AI** is an AI-powered document assistant that allows users to upload multiple PDF documents and interact with their content through natural language questions.

Built using Python, Streamlit, Google Gemini API, and FAISS, the application helps users retrieve relevant information from uploaded documents and generate intelligent, context-aware answers.

Instead of manually searching through lengthy PDF files, users can simply upload their documents and ask questions.
## 🚀 Live Demo

Try DocuMind AI here:

**[Open DocuMind AI – Live Application](https://chattwithpdfss.streamlit.app/)**

Upload your PDF documents, ask questions, and get AI-powered answers instantly.

## 🚀 Features

- **Multiple PDF Upload:** Upload multiple PDF documents simultaneously.
- **AI-Powered Question Answering:** Ask questions about uploaded documents using natural language.
- **RAG Architecture:** Retrieve relevant document content before generating answers.
- **Semantic Search:** Find relevant information using vector similarity search.
- **Google Gemini Integration:** Generate intelligent responses using Google's Gemini API.
- **Interactive Interface:** User-friendly interface developed with Streamlit.
- **Context-Aware Responses:** Generate answers based on retrieved document information.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Frontend and user interface |
| PyPDF2 | Extract text from PDF documents |
| Google Gemini API | AI-powered response generation |
| NumPy | Numerical and vector operations |
| FAISS | Efficient vector similarity search |
| RAG | Document-based question answering |

## 🏗️ Project Architecture

The application follows a Retrieval-Augmented Generation (RAG) workflow.

1. **Document Upload:** Users upload one or more PDF files.
2. **Text Extraction:** PyPDF2 extracts text from uploaded documents.
3. **Text Chunking:** Extracted text is divided into smaller chunks for efficient retrieval.
4. **Embedding Generation:** Text chunks are converted into vector representations using the configured embedding model.
5. **Vector Storage:** FAISS stores and indexes the vectors for similarity search.
6. **User Query:** The user asks a question through the Streamlit interface.
7. **Similarity Search:** The system retrieves relevant document chunks.
8. **AI Response Generation:** Retrieved context and the user question are passed to Google Gemini.
9. **Final Answer:** Gemini generates a context-aware response and displays it in the interface.

## 📂 Project Structure

```text
DocuMind-AI/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
├── README.md
│
└── assets/
    └── screenshot.png
```

*Note: Update this structure according to your actual project files.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/DocuMind-AI.git
```

### 2. Navigate to the Project

```bash
cd DocuMind-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Gemini API Key

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your API key to GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💡 How to Use

1. Open the DocuMind AI application.
2. Upload one or more PDF documents.
3. Wait for document processing.
4. Enter your question in the chat interface.
5. Get an AI-generated answer based on the uploaded documents.

## 🎯 Use Cases

- Students can ask questions from study materials.
- Professionals can extract information from business reports.
- Researchers can analyze academic papers.
- Employees can retrieve information from company documentation.
- Users can interact with lengthy PDF documents more efficiently.

## 🔐 Security

- Keep API credentials in environment variables.
- Add `.env` and virtual environment folders to `.gitignore`.
- Avoid uploading confidential documents to third-party AI services without authorization.

## 🔮 Future Enhancements

- Chat history and conversation memory.
- Source citations with PDF page numbers.
- Support for Word and Excel documents.
- Download AI-generated summaries.
- Improved document processing and retrieval.
- User authentication and document management.

## 👨‍💻 Author

**Your Name**

Vinay Kumar Maurya


---

⭐ If you find this project useful, consider giving it a star!
﻿# DocuMind-AI

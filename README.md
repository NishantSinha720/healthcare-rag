# 🏥 Healthcare RAG Chatbot

An intelligent **Retrieval-Augmented Generation (RAG)** based chatbot that answers healthcare-related queries using custom data and LLMs.

---

## 🚀 Features

* 🔍 Context-aware question answering
* 📄 Uses custom healthcare documents
* 🤖 Powered by LLM (Ollama / HuggingFace)
* ⚡ Fast retrieval using FAISS vector store
* 🌐 Simple UI with Streamlit

---

## 🛠️ Tech Stack

* Python
* LangChain
* FAISS
* HuggingFace Embeddings
* Ollama (LLM)
* Streamlit

---

## 📂 Project Structure

```
healthcare-rag/
│── app_ui.py
│── main.py
│── requirements.txt
│── data/
│── .gitignore
```

---

## ⚙️ Installation

### 1. Clone repo

```bash
git clone https://github.com/your-username/healthcare-rag.git
cd healthcare-rag
```

### 2. Create virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Application

```bash
streamlit run app_ui.py
```

---

## 💡 How it works

1. Load healthcare documents
2. Convert into embeddings
3. Store in FAISS vector database
4. Retrieve relevant context
5. Generate answer using LLM

---

## 📌 Use Cases

* Medical Q&A assistant
* Healthcare knowledge base
* Patient support chatbot

---

## ⚠️ Disclaimer

This project is for **educational purposes only** and should not be used as a substitute for professional medical advice.

---

## 👨‍💻 Author

**Nishant Sinha**

# Project 3: PDF Q&A with RAG

This is an interactive web application that allows you to "chat" with any PDF document. It uses a Retrieval-Augmented Generation (RAG) architecture to find the most relevant sections of the PDF to answer your questions.

**Live App Demo:** `[We can add Streamlit.app URL here once deployed]`

## 1. Business Problem
Professionals (like lawyers, researchers, and students) often need to find specific information in large, dense documents (e.g., 10-K reports, academic papers, legal contracts). Reading the entire document is inefficient. This tool allows them to find answers instantly by asking plain-English questions.

## 2. Technical Solution
1.  **Frontend (UI):** Built with **Streamlit**, providing a simple, user-friendly interface for file uploading and text input.
2.  **PDF Processing:** When a PDF is uploaded, it's loaded using **LangChain's** `PyPDFLoader` and split into smaller, overlapping text chunks using `RecursiveCharacterTextSplitter`.
3.  **Embeddings:** Each text chunk is converted into a numerical vector (an "embedding") using a **Sentence-Transformers** model (`all-MiniLM-L6-v2`) via `HuggingFaceEmbeddings`. This model is downloaded and run locally.
4.  **Vector Store (Retrieval):** The embeddings are stored in a persistent **ChromaDB** vector store saved to the local disk (`chroma_db_persistent/`). When a user asks a query, their query is also embedded, and ChromaDB performs a similarity search to find the top `k` most relevant text chunks from the original PDF.
5.  **Answer (Generation):** For simplicity in this demo, the app *retrieves* and displays these relevant chunks directly, providing the user with the exact context from the document that likely answers their question, along with the source page number.

## 3. How to Run Locally
1.  Clone the main repository (`Data Science Projects`).
2.  Navigate to the `project_3_rag_app` folder: `cd project_3_rag_app`
3.  Create and activate a virtual environment:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate # (or .\.venv\Scripts\activate on Windows)
    ```
4.  Install dependencies: `pip install -r requirements.txt` (This may take a few minutes the first time as it downloads embedding models).
5.  Run the Streamlit app:
    ```bash
    streamlit run app.py
    ```
6.  Your browser will open the app automatically. Upload a PDF, click "Process PDF", and start asking questions!

## 4. Key Considerations
* **Persistence:** The ChromaDB vector store is saved locally to the `chroma_db_persistent/` directory. This means you only need to process a PDF once. The next time you run the app, you can click "Load Existing Vector Store" (if the directory exists).
* **`.gitignore`:** The `chroma_db_persistent/` directory is included in `.gitignore` as vector stores can become large and shouldn't be committed to version control.
* **Embeddings Model:** Uses the `all-MiniLM-L6-v2` model, which runs locally and doesn't require API keys. Performance is good for many general tasks.
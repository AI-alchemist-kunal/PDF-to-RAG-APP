# project_3_rag_app/app.py
import streamlit as st
import tempfile
import os
import shutil # For removing directory tree
from langchain_community.document_loaders import PyPDFLoader # Updated import
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings # Updated import
from langchain_community.vectorstores import Chroma # Updated import

# --- Configuration ---
MODEL_NAME = "all-MiniLM-L6-v2"
DB_DIR = "chroma_db_persistent" # Use a distinct name for persistence

# --- Helper Functions ---
@st.cache_resource # Caching the model is crucial for performance
def load_embeddings():
    """Load the HuggingFace embeddings model."""
    try:
        embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
        return embeddings
    except Exception as e:
        st.error(f"Failed to load embeddings model: {e}")
        return None

def process_and_store_pdf(pdf_file, embeddings, persist_directory):
    """Loads, splits, embeds, and stores PDF chunks in ChromaDB."""
    tmp_file_path = None
    try:
        # Ensure the persist directory exists and is empty
        if os.path.exists(persist_directory):
            shutil.rmtree(persist_directory) # Remove old database
        os.makedirs(persist_directory) # Recreate directory

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_file.getvalue())
            tmp_file_path = tmp_file.name

        st.write(f"Processing PDF: {pdf_file.name}")
        loader = PyPDFLoader(tmp_file_path)
        documents = loader.load()

        if not documents:
            st.error("Could not load documents from PDF.")
            return None

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        splits = text_splitter.split_documents(documents)

        if not splits:
            st.error("Could not split document into chunks.")
            return None
        st.write(f"Split into {len(splits)} chunks.")

        # Create and persist the vector store
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=persist_directory # Save DB to this directory
        )
        st.success(f"PDF processed. Vector store created and saved to {persist_directory}")
        return vectorstore

    except Exception as e:
        st.error(f"Error during PDF processing: {e}")
        return None
    finally:
        if tmp_file_path and os.path.exists(tmp_file_path):
            os.remove(tmp_file_path) # Clean up temp file

def load_vector_store(persist_directory, embeddings):
     """Loads an existing ChromaDB vector store."""
     if not os.path.exists(persist_directory):
         st.warning("No existing vector store found. Please upload and process a PDF.")
         return None
     try:
         vectorstore = Chroma(
             persist_directory=persist_directory,
             embedding_function=embeddings
         )
         st.info("Existing vector store loaded.")
         return vectorstore
     except Exception as e:
         st.error(f"Error loading vector store: {e}")
         return None

# --- Streamlit App UI ---
st.set_page_config(page_title="Chat with Your PDF", page_icon="📄")
st.title("Chat With Your PDF 📄")
st.markdown("""
Upload a PDF, process it to create a searchable vector store, 
and then ask questions about its content.
""")

# Load embeddings model (cached)
embeddings = load_embeddings()
if embeddings is None:
    st.stop() # Stop execution if model fails to load

# Session state to manage vector store persistence
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_pdf_name" not in st.session_state:
    st.session_state.processed_pdf_name = None

# Sidebar for PDF Upload and Processing
with st.sidebar:
    st.header("1. Process PDF")
    uploaded_file = st.file_uploader("Upload PDF document", type="pdf", key="pdf_uploader")

    if uploaded_file is not None:
        st.write(f"File '{uploaded_file.name}' uploaded.")
        # Only show process button if file is uploaded
        if st.button("Process PDF", key="process_button"):
            with st.spinner("Processing PDF... Creating vector store..."):
                st.session_state.vectorstore = process_and_store_pdf(uploaded_file, embeddings, DB_DIR)
                if st.session_state.vectorstore:
                    st.session_state.processed_pdf_name = uploaded_file.name # Store name
                else:
                    st.session_state.processed_pdf_name = None # Reset on failure
    else:
        # Option to load existing DB if no file is uploaded
        if os.path.exists(DB_DIR):
            if st.button("Load Existing Vector Store", key="load_db_button"):
                 with st.spinner("Loading vector store..."):
                    st.session_state.vectorstore = load_vector_store(DB_DIR, embeddings)
                    # We don't know the name of the PDF for a previously saved DB
                    st.session_state.processed_pdf_name = "Previously Processed PDF" 
        
        # Clear state if file is removed
        st.session_state.vectorstore = None
        st.session_state.processed_pdf_name = None

# Main area for Q&A
st.header("2. Ask Questions")

if st.session_state.vectorstore is not None:
    if st.session_state.processed_pdf_name:
         st.success(f"Ready to answer questions about: **{st.session_state.processed_pdf_name}**")
    else:
         st.success("Vector store loaded. Ready to answer questions.")

    query = st.text_input("Enter your question:", key="query_input")

    if query:
        with st.spinner("Searching for relevant sections..."):
            try:
                # Retrieve relevant documents
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3}) # Top 3
                relevant_docs = retriever.get_relevant_documents(query)

                st.subheader("Relevant Information Found:")
                if not relevant_docs:
                    st.warning("Could not find relevant sections for your query in the document.")
                else:
                    for i, doc in enumerate(relevant_docs):
                        st.markdown(f"**Result {i+1} (Source: Page {doc.metadata.get('page', 'N/A')})**")
                        st.info(f"{doc.page_content[:500]}...") # Show snippet
                        with st.expander("Show Full Text"):
                            st.text(doc.page_content)
                        st.divider()
            except Exception as e:
                st.error(f"An error occurred during search: {e}")
else:
    st.info("Please upload and process a PDF using the sidebar, or load an existing vector store.")
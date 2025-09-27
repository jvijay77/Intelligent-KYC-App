import streamlit as st
import pandas as pd
import numpy as np
import faiss
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import pickle
import os
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict, Any
import PyPDF2
import docx
from io import BytesIO
import base64
import time

# ---- Streamlit page config
st.set_page_config(
    page_title="KYC AI - Customer Intelligence Platform",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- Session state init
if 'faiss_index' not in st.session_state:
    st.session_state.faiss_index = None
if 'embeddings_model' not in st.session_state:
    st.session_state.embeddings_model = None
if 'customer_data' not in st.session_state:
    st.session_state.customer_data = {}
if 'document_metadata' not in st.session_state:
    st.session_state.document_metadata = []
if 'selected_gemini_model' not in st.session_state:
    st.session_state.selected_gemini_model = None

# ---- Gemini config helpers (current SDK expects v1 model ids)
PREFERRED_GEMINI_MODELS = [
    "models/gemini-2.5-flash",
    "models/gemini-2.0-flash",
    "models/gemini-1.5-flash",  # last-resort fallback
]

def _pick_available_gemini_model() -> str:
    """
    Returns the first preferred Gemini model that is available to this API key.
    Falls back to 'models/gemini-2.5-flash' if list_models fails.
    """
    try:
        available = {m.name for m in genai.list_models()}
        for m in PREFERRED_GEMINI_MODELS:
            if m in available:
                return m
    except Exception:
        pass
    return PREFERRED_GEMINI_MODELS[0]

class KYCAISystem:
    def __init__(self):
        self.embedding_model = None
        self.faiss_index = None
        self.dimension = 384  # all-MiniLM-L6-v2 dimension
        self.document_texts = []
        self.metadata = []

    def initialize_components(self):
        """Initialize embedding model and FAISS index"""
        try:
            if self.embedding_model is None:
                with st.spinner("Loading embedding model..."):
                    self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                    st.session_state.embeddings_model = self.embedding_model

            if self.faiss_index is None:
                self.faiss_index = faiss.IndexFlatL2(self.dimension)
                st.session_state.faiss_index = self.faiss_index

            return True
        except Exception as e:
            st.error(f"Error initializing components: {str(e)}")
            return False

    def extract_text_from_file(self, uploaded_file):
        """Extract text from uploaded files"""
        try:
            file_type = uploaded_file.type

            if file_type == "application/pdf":
                pdf_reader = PyPDF2.PdfReader(BytesIO(uploaded_file.read()))
                text = ""
                for page in pdf_reader.pages:
                    # PyPDF2 returns None if text-extraction fails; guard it
                    page_text = page.extract_text() or ""
                    text += page_text + "\n"
                return text

            elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                doc = docx.Document(BytesIO(uploaded_file.read()))
                text = ""
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
                return text

            elif file_type == "text/plain":
                return uploaded_file.read().decode("utf-8")

            else:
                st.warning(f"Unsupported file type: {file_type}")
                return None

        except Exception as e:
            st.error(f"Error extracting text from file: {str(e)}")
            return None

    def chunk_text(self, text, chunk_size=500, overlap=50):
        """Split text into chunks for better embedding"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap
        return chunks

    def add_to_vector_db(self, texts, customer_name, document_name, document_type):
        """Add documents to FAISS vector database"""
        try:
            if not self.embedding_model or not self.faiss_index:
                st.error("System not initialized properly")
                return False

            # Create embeddings
            embeddings = self.embedding_model.encode(texts)

            # Add to FAISS index
            self.faiss_index.add(embeddings.astype('float32'))

            # Store metadata
            for i, text in enumerate(texts):
                metadata = {
                    'customer_name': customer_name,
                    'document_name': document_name,
                    'document_type': document_type,
                    'chunk_index': i,
                    'text': text,
                    'timestamp': datetime.now().isoformat()
                }
                self.metadata.append(metadata)
                st.session_state.document_metadata.append(metadata)

            # Update customer data
            if customer_name not in st.session_state.customer_data:
                st.session_state.customer_data[customer_name] = {
                    'documents': [],
                    'last_updated': datetime.now().isoformat()
                }

            st.session_state.customer_data[customer_name]['documents'].append({
                'name': document_name,
                'type': document_type,
                'chunks': len(texts),
                'timestamp': datetime.now().isoformat()
            })

            # Keep last_updated fresh
            st.session_state.customer_data[customer_name]['last_updated'] = datetime.now().isoformat()

            return True

        except Exception as e:
            st.error(f"Error adding to vector database: {str(e)}")
            return False

    def search_vector_db(self, query, k=5):
        """Search the vector database"""
        try:
            if not self.embedding_model or not self.faiss_index:
                return []

            if self.faiss_index.ntotal == 0:
                return []

            # Create query embedding
            query_embedding = self.embedding_model.encode([query])

            # Search FAISS index
            distances, indices = self.faiss_index.search(query_embedding.astype('float32'), k)

            # Get relevant documents
            results = []
            for i, idx in enumerate(indices[0]):
                if idx < len(st.session_state.document_metadata):
                    result = st.session_state.document_metadata[idx].copy()
                    result['similarity_score'] = float(1 / (1 + distances[0][i]))  # Convert distance to similarity
                    results.append(result)

            return results

        except Exception as e:
            st.error(f"Error searching vector database: {str(e)}")
            return []

    def generate_response_with_gemini(self, query, context_docs, customer_name=None):
        """Generate response using Gemini (v1)"""
        try:
            # Get API key (sidebar sets GEMINI_API_KEY env)
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                api_key = st.secrets.get("GEMINI_API_KEY") if hasattr(st, "secrets") else None

            if not api_key:
                st.error("Gemini API key not found. Set it in the sidebar or as GEMINI_API_KEY.")
                return "I can't generate a response without a Gemini API key. Please configure your key."

            # Configure SDK
            genai.configure(api_key=api_key)

            # Pick an available model (you listed models/gemini-2.5-flash)
            model_name = _pick_available_gemini_model()
            st.session_state.selected_gemini_model = model_name
            model = genai.GenerativeModel(model_name)

            # Prepare context
            context = "\n\n".join([doc["text"] for doc in context_docs])
            customer_info = f"Customer: {customer_name}\n\n" if customer_name else ""

            # Prompt
            prompt = f"""
You are an AI assistant specializing in customer intelligence and KYC (Know Your Customer) analysis.

{customer_info}Context from customer documents:
{context}

User Query: {query}

Please provide a comprehensive response that:
1) Directly answers the user's question
2) Provides actionable insights based on the customer data
3) Identifies top 3–5 customer priorities with confidence levels
4) Suggests relevant Prodapt solutions or capabilities
5) Includes specific KPIs or metrics when relevant

Format your response clearly with headers and bullet points where appropriate.
"""

            # Call Gemini (non-streaming) with light retry for transient 429/503
            for attempt in range(3):
                try:
                    resp = model.generate_content(prompt)
                    break
                except Exception as ex:
                    msg = str(ex)
                    if any(code in msg for code in ("429", "503")) and attempt < 2:
                        time.sleep(2 ** attempt)  # 1s, 2s backoff
                        continue
                    raise

            if not getattr(resp, "text", None):
                return "I couldn't generate a response for this prompt. Try refining the question or adding more documents."

            return resp.text

        except Exception as e:
            msg = str(e)
            if "404" in msg and "models/" in msg:
                return (
                    "The requested Gemini model was not found for this API key. "
                    "Ensure your key has access to Gemini 2.x and try again."
                )
            st.error(f"Error generating response with Gemini: {msg}")
            return f"I encountered an error while generating the response. Error: {msg}"

    def save_data(self):
        """Save FAISS index and metadata to disk"""
        try:
            os.makedirs('data', exist_ok=True)

            # Save FAISS index
            if self.faiss_index and self.faiss_index.ntotal > 0:
                faiss.write_index(self.faiss_index, 'data/faiss_index.index')

            # Save metadata
            with open('data/metadata.json', 'w') as f:
                json.dump(st.session_state.document_metadata, f, indent=2)

            # Save customer data
            with open('data/customer_data.json', 'w') as f:
                json.dump(st.session_state.customer_data, f, indent=2)

            return True

        except Exception as e:
            st.error(f"Error saving data: {str(e)}")
            return False

    def load_data(self):
        """Load FAISS index and metadata from disk"""
        try:
            # Load FAISS index
            if os.path.exists('data/faiss_index.index'):
                self.faiss_index = faiss.read_index('data/faiss_index.index')
                st.session_state.faiss_index = self.faiss_index

            # Load metadata
            if os.path.exists('data/metadata.json'):
                with open('data/metadata.json', 'r') as f:
                    st.session_state.document_metadata = json.load(f)

            # Load customer data
            if os.path.exists('data/customer_data.json'):
                with open('data/customer_data.json', 'r') as f:
                    st.session_state.customer_data = json.load(f)

            return True

        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return False

# ---- Initialize the system
kyc_system = KYCAISystem()

def main():
    # Header
    st.title("🎯 KYC AI - Customer Intelligence Platform")
    st.markdown("*From Cold Call to Hyper-personalized Customer Experience*")

    # Initialize system
    if not kyc_system.initialize_components():
        st.error("Failed to initialize the system. Please refresh the page.")
        return

    # Load existing data
    kyc_system.load_data()

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # API Key input
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            help="Enter your Google AI Studio key (not Vertex). Stored in this session only."
        )
        if api_key:
            os.environ['GEMINI_API_KEY'] = api_key

        # Show which model is selected (after first generation it will appear)
        if st.session_state.selected_gemini_model:
            st.caption(f"Using: `{st.session_state.selected_gemini_model}`")

        st.divider()

        # System stats
        st.header("📊 System Stats")
        total_customers = len(st.session_state.customer_data)
        total_documents = len(st.session_state.document_metadata)
        st.metric("Total Customers", total_customers)
        st.metric("Total Documents", total_documents)

        st.divider()

        # Data management
        st.header("💾 Data Management")
        if st.button("💾 Save Data", type="primary"):
            if kyc_system.save_data():
                st.success("Data saved successfully!")

        if st.button("🔄 Reload Data"):
            if kyc_system.load_data():
                st.success("Data reloaded successfully!")
                st.rerun()

    # Main tabs
    tab1, tab2 = st.tabs(["🔍 Customer Intelligence", "📤 Data Upload"])

    with tab1:
        customer_intelligence_tab(kyc_system)

    with tab2:
        data_upload_tab(kyc_system)

def customer_intelligence_tab(kyc_system):
    st.header("🔍 Customer Intelligence Dashboard")

    # Customer selection
    customers = list(st.session_state.customer_data.keys())

    if not customers:
        st.info("👋 No customers available yet. Please upload some customer data in the 'Data Upload' tab first.")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        selected_customer = st.selectbox(
            "Select Customer:",
            options=["All Customers"] + customers,
            index=0
        )

    with col2:
        if selected_customer != "All Customers":
            customer_data = st.session_state.customer_data[selected_customer]
            st.metric("Documents", len(customer_data['documents']))

    # Customer overview
    if selected_customer != "All Customers":
        show_customer_overview(selected_customer)
    else:
        show_all_customers_overview()

    st.divider()

    # Query interface
    st.subheader("💬 Ask Questions About Your Customers")

    query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are the top priorities for this customer? What solutions would benefit them most?"
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        search_button = st.button("🔍 Search", type="primary")
    with col2:
        include_graphs = st.checkbox("Include Visualizations", value=True)

    if search_button and query:
        with st.spinner("Searching customer data and generating insights..."):
            # Search vector database
            if selected_customer != "All Customers":
                # Filter results for specific customer
                all_results = kyc_system.search_vector_db(query, k=10)
                results = [r for r in all_results if r['customer_name'] == selected_customer][:5]
                customer_context = selected_customer
            else:
                results = kyc_system.search_vector_db(query, k=5)
                customer_context = None

            if results:
                # Display search results
                with st.expander("📄 Relevant Documents Found", expanded=False):
                    for i, result in enumerate(results):
                        st.write(f"**Document {i+1}:** {result['document_name']}")
                        st.write(f"**Customer:** {result['customer_name']}")
                        st.write(f"**Similarity:** {result['similarity_score']:.2%}")
                        st.write(f"**Content:** {result['text'][:200]}...")
                        st.divider()

                # Generate AI response
                response = kyc_system.generate_response_with_gemini(
                    query, results, customer_context
                )

                st.subheader("🤖 AI Insights")
                st.write(response)

                # Generate visualizations if requested
                if include_graphs:
                    generate_customer_visualizations(results, selected_customer)

            else:
                st.warning("No relevant documents found for your query. Try rephrasing your question or upload more customer data.")

def show_customer_overview(customer_name):
    """Display overview for a specific customer"""
    customer_data = st.session_state.customer_data[customer_name]

    st.subheader(f"📋 {customer_name} - Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Documents", len(customer_data['documents']))

    with col2:
        # Count total chunks
        total_chunks = sum(doc['chunks'] for doc in customer_data['documents'])
        st.metric("Data Points", total_chunks)

    with col3:
        last_updated = datetime.fromisoformat(customer_data['last_updated'])
        st.metric("Last Updated", last_updated.strftime("%Y-%m-%d"))

    # Document breakdown
    if customer_data['documents']:
        st.subheader("📚 Document Breakdown")

        # Create DataFrame for better display
        doc_df = pd.DataFrame(customer_data['documents'])
        doc_df['timestamp'] = pd.to_datetime(doc_df['timestamp'])
        doc_df = doc_df.sort_values('timestamp', ascending=False)

        st.dataframe(
            doc_df[['name', 'type', 'chunks', 'timestamp']],
            column_config={
                'name': 'Document Name',
                'type': 'Type',
                'chunks': 'Data Points',
                'timestamp': st.column_config.DatetimeColumn('Upload Date')
            },
            use_container_width=True
        )

def show_all_customers_overview():
    """Display overview for all customers"""
    st.subheader("👥 All Customers Overview")

    if not st.session_state.customer_data:
        st.info("No customer data available.")
        return

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    total_customers = len(st.session_state.customer_data)
    total_docs = sum(len(data['documents']) for data in st.session_state.customer_data.values())
    total_chunks = sum(
        sum(doc['chunks'] for doc in data['documents'])
        for data in st.session_state.customer_data.values()
    )

    with col1:
        st.metric("Total Customers", total_customers)
    with col2:
        st.metric("Total Documents", total_docs)
    with col3:
        st.metric("Total Data Points", total_chunks)
    with col4:
        avg_docs = total_docs / total_customers if total_customers > 0 else 0
        st.metric("Avg Docs/Customer", f"{avg_docs:.1f}")

    # Customer breakdown
    customer_list = []
    for name, data in st.session_state.customer_data.items():
        customer_list.append({
            'Customer': name,
            'Documents': len(data['documents']),
            'Data Points': sum(doc['chunks'] for doc in data['documents']),
            'Last Updated': datetime.fromisoformat(data['last_updated']).strftime("%Y-%m-%d")
        })

    if customer_list:
        df = pd.DataFrame(customer_list)
        st.dataframe(df, use_container_width=True)

def generate_customer_visualizations(results, customer_name):
    """Generate visualizations based on search results"""
    st.subheader("📊 Customer Insights Visualization")

    try:
        # Document type distribution
        doc_types = {}
        customers = {}

        for result in results:
            doc_type = result['document_type']
            customer = result['customer_name']

            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
            customers[customer] = customers.get(customer, 0) + 1

        col1, col2 = st.columns(2)

        with col1:
            if len(doc_types) > 1:
                fig_pie = px.pie(
                    values=list(doc_types.values()),
                    names=list(doc_types.keys()),
                    title="Document Types Distribution"
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            if customer_name == "All Customers" and len(customers) > 1:
                fig_bar = px.bar(
                    x=list(customers.keys()),
                    y=list(customers.values()),
                    title="Relevant Documents by Customer"
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        # Similarity scores
        if len(results) > 1:
            similarity_df = pd.DataFrame([
                {
                    'Document': result['document_name'][:30] + "...",
                    'Similarity Score': result['similarity_score'],
                    'Customer': result['customer_name']
                }
                for result in results
            ])

            fig_similarity = px.bar(
                similarity_df,
                x='Document',
                y='Similarity Score',
                color='Customer',
                title="Document Relevance Scores",
                hover_data=['Customer']
            )
            fig_similarity.update_xaxes(tickangle=45)
            st.plotly_chart(fig_similarity, use_container_width=True)

    except Exception as e:
        st.error(f"Error generating visualizations: {str(e)}")

def data_upload_tab(kyc_system):
    st.header("📤 Data Upload & Management")

    # Upload interface
    st.subheader("📁 Upload Customer Documents")

    col1, col2 = st.columns([2, 1])

    with col1:
        customer_name = st.text_input(
            "Customer Name:",
            placeholder="Enter customer name (e.g., TechCorp Inc.)"
        )

    with col2:
        document_type = st.selectbox(
            "Document Type:",
            ["Company Profile", "Financial Report", "Meeting Notes", "Proposal", "Contract", "Other"]
        )

    # File upload
    uploaded_files = st.file_uploader(
        "Choose files to upload:",
        type=['pdf', 'docx', 'txt'],
        accept_multiple_files=True,
        help="Supported formats: PDF, Word documents, Text files"
    )

    if uploaded_files and customer_name:
        if st.button("🚀 Process and Upload", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()

            total_files = len(uploaded_files)
            processed_files = 0

            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")

                # Extract text from file
                text = kyc_system.extract_text_from_file(uploaded_file)

                if text:
                    # Chunk the text
                    chunks = kyc_system.chunk_text(text)

                    # Add to vector database
                    success = kyc_system.add_to_vector_db(
                        chunks, customer_name, uploaded_file.name, document_type
                    )

                    if success:
                        processed_files += 1
                        st.success(f"✅ Processed: {uploaded_file.name} ({len(chunks)} chunks)")
                    else:
                        st.error(f"❌ Failed to process: {uploaded_file.name}")
                else:
                    st.error(f"❌ Could not extract text from: {uploaded_file.name}")

                # Update progress
                progress_bar.progress((i + 1) / total_files)

            status_text.text("Upload complete!")

            if processed_files > 0:
                st.balloons()
                st.success(f"🎉 Successfully processed {processed_files}/{total_files} files!")

                # Auto-save data
                kyc_system.save_data()

            # Clear the progress bar after a short delay
            time.sleep(1.5)
            progress_bar.empty()
            status_text.empty()

    st.divider()

    # URL input for web content
    st.subheader("🌐 Add Web Content")

    col1, col2 = st.columns([3, 1])
    with col1:
        url_input = st.text_input(
            "Enter URL:",
            placeholder="https://example.com/company-info"
        )

    with col2:
        if st.button("📥 Fetch Content"):
            if url_input and customer_name:
                st.info("Web scraping feature coming soon!")
            else:
                st.warning("Please enter both customer name and URL")

    st.divider()

    # Manual text input
    st.subheader("✍️ Add Manual Notes")

    manual_text = st.text_area(
        "Enter customer information manually:",
        height=200,
        placeholder="Enter meeting notes, customer insights, or any relevant information..."
    )

    if manual_text and customer_name:
        if st.button("💾 Save Notes"):
            chunks = kyc_system.chunk_text(manual_text)
            success = kyc_system.add_to_vector_db(
                chunks, customer_name, "Manual Notes", "Notes"
            )

            if success:
                st.success(f"✅ Added manual notes ({len(chunks)} chunks)")
                kyc_system.save_data()
            else:
                st.error("❌ Failed to save notes")

    st.divider()

    # Data management
    st.subheader("🗂️ Data Management")

    if st.session_state.customer_data:
        # Export data
        col1, col2 = st.columns(2)

        with col1:
            if st.button("📊 Export Customer Data"):
                # Create export data
                export_data = {
                    'customers': st.session_state.customer_data,
                    'metadata': st.session_state.document_metadata,
                    'export_timestamp': datetime.now().isoformat()
                }

                json_str = json.dumps(export_data, indent=2)
                st.download_button(
                    label="⬇️ Download JSON",
                    data=json_str,
                    file_name=f"kyc_data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )

        with col2:
            if st.button("🗑️ Clear All Data", type="secondary"):
                if st.checkbox("⚠️ I understand this will delete all data"):
                    st.session_state.customer_data = {}
                    st.session_state.document_metadata = []
                    st.session_state.faiss_index = faiss.IndexFlatL2(kyc_system.dimension)
                    kyc_system.faiss_index = st.session_state.faiss_index

                    # Clear saved files
                    for file in ['data/faiss_index.index', 'data/metadata.json', 'data/customer_data.json']:
                        if os.path.exists(file):
                            os.remove(file)

                    st.success("🧹 All data cleared!")
                    st.rerun()

if __name__ == "__main__":
    main()

import streamlit as st
import os
import sys
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from models.llm import get_medical_model
from models.embeddings import get_embedding_model
from utils.rag_utils import (
    load_documents, create_vector_store, query_medical_knowledge, format_medical_context, 
    clear_vector_store, load_existing_vector_store, get_document_info, load_sample_cancer_report,
    test_rag_functionality, add_documents_to_existing_store
)
from utils.web_search import search_medical_information, format_web_search_results
from config.config import MEDICAL_SYSTEM_PROMPT, GROQ_API_KEY

# Set page config
st.set_page_config(
    page_title="MediAssist AI - Medical Information Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_medical_chat_response(chat_model, messages, system_prompt, response_mode="detailed", use_rag=False, vector_store=None, use_web_search=False):
    """Enhanced medical chat response with RAG and web search"""
    try:
        # Get the latest user message
        user_message = messages[-1]["content"] if messages else ""
        
        # Prepare medical context
        medical_context = ""
        
        # RAG: Retrieve relevant medical documents
        if use_rag and vector_store and user_message:
            try:
                relevant_docs = query_medical_knowledge(user_message, vector_store)
                medical_context += format_medical_context(relevant_docs)
            except Exception as e:
                medical_context += f"\n\n⚠️ Document search temporarily unavailable: {str(e)}"
        
        # Web Search: Get latest medical research
        web_context = ""
        if use_web_search and user_message:
            try:
                search_results = search_medical_information(user_message)
                web_context = format_web_search_results(search_results)
            except Exception as e:
                web_context = f"\n\n⚠️ Web search temporarily unavailable: {str(e)}"
        
        # Adjust system prompt based on response mode for medical context
        mode_instruction = "Provide a concise, focused medical summary." if response_mode == "concise" else "Provide comprehensive medical information with context, potential considerations, and clear disclaimers."
        
        enhanced_system_prompt = f"""
        {system_prompt}
        
        RESPONSE STYLE: {mode_instruction}
        
        ADDITIONAL CONTEXT:
        {medical_context}
        {web_context}
        
        MEDICAL RESPONSE GUIDELINES:
        1. Start with a clear disclaimer about AI limitations in medical advice
        2. Structure information clearly: overview, symptoms, causes, treatments, when to see a doctor
        3. Cite sources when using external information
        4. Use simple language but maintain medical accuracy
        5. Always end with recommendation to consult healthcare professionals for personal medical concerns
        """
        
        # Prepare messages for the model
        formatted_messages = [SystemMessage(content=enhanced_system_prompt)]
        
        # Add conversation history (excluding the last message)
        for msg in messages[:-1]:
            if msg["role"] == "user":
                formatted_messages.append(HumanMessage(content=msg["content"]))
            else:
                formatted_messages.append(AIMessage(content=msg["content"]))
        
        # Add the latest user message
        formatted_messages.append(HumanMessage(content=user_message))
        
        # Get response from medical model
        response = chat_model.invoke(formatted_messages)
        return response.content
    
    except Exception as e:
        return f" Error getting medical response: {str(e)}\n\nPlease try again or check your connection."

def medical_instructions_page():
    """Medical-specific instructions page"""
    st.title(" MediAssist AI - Medical Information Assistant")
    
    st.markdown("""
    ## Welcome to Your Medical Research Assistant
    
    **MediAssist AI** helps you understand medical information, research health topics, and analyze medical documents - all while emphasizing the importance of professional healthcare.
    
    ### 🚨 Important Medical Disclaimer
    
    > **This AI assistant provides educational information only and is NOT a substitute for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare providers for personal medical concerns.**
    
    ## 📚 Key Features
    
    ### 1. Medical Document Analysis
    - Upload medical journals, research papers, or health documents
    - AI will reference these documents when answering your questions
    - Supports PDF, DOCX, and TXT formats
    
    ### 2. Latest Research Search
    - Get current medical research from credible sources
    - Automatically prioritizes .gov, .edu, and established medical websites
    - Real-time information retrieval
    
    ### 3. Response Modes
    - **Concise**: Quick summaries for busy healthcare professionals
    - **Detailed**: Comprehensive explanations with context and considerations
    
    ## Setup Instructions
    
    ### API Configuration
    1. **Groq API Key**: Required for AI responses
       - Get from: [Groq Console](https://console.groq.com/keys)
       - Set as environment variable: `GROQ_API_KEY`
    
    2. **Serper API Key** (Optional): Enhanced web search
       - Get from: [Serper Dev](https://serper.dev/)
       - Set as: `SERPER_API_KEY`
    
    ### Getting Started
    1. Go to the **Medical Chat** page
    2. Configure your preferred settings in the sidebar
    3. Upload medical documents if needed
    4. Start asking medical research questions!
    
    ## 💡 Example Use Cases
    
    - Researching medication side effects
    - Understanding medical conditions
    - Analyzing clinical trial results
    - Medical education and terminology
    - Healthcare policy research
    
    ## ⚠️ Safety Guidelines
    
    - Never disregard professional medical advice
    - Seek emergency care for serious symptoms
    - Verify AI information with trusted sources
    - This tool is for educational purposes only
    
    ---
    
    Ready to begin? Navigate to the **Medical Chat** page using the sidebar!
    """)

def medical_chat_page():
    """Enhanced medical chat interface"""
    st.title(" MediAssist AI")
    
   
    
    # Initialize session state variables
    if "medical_messages" not in st.session_state:
        st.session_state.medical_messages = []
    if "medical_vector_store" not in st.session_state:
        st.session_state.medical_vector_store = None
    if "documents_loaded" not in st.session_state:
        st.session_state.documents_loaded = False
    if "medical_response_mode" not in st.session_state:
        st.session_state.medical_response_mode = "detailed"
    if "use_medical_rag" not in st.session_state:
        st.session_state.use_medical_rag = False
    if "use_medical_web_search" not in st.session_state:
        st.session_state.use_medical_web_search = True  # Default enabled for medical
    if "document_info" not in st.session_state:
        st.session_state.document_info = {"documents": 0, "sources": [], "total_chunks": 0}
    
    # Medical sidebar controls
    with st.sidebar:
        # st.header("⚕️ Medical Controls")
        
        # # API Status
        # if GROQ_API_KEY:
        #     st.success(" Groq API Configured")
        # else:
        #     st.error(" Groq API Required")
        #     st.info("Set GROQ_API_KEY in your environment variables")
        
        # Response mode for medical context
        st.subheader("Response Style")
        st.session_state.medical_response_mode = st.radio(
            "Medical Information Detail:",
            ["concise", "detailed"],
            index=1,
            help="Concise: Quick summaries | Detailed: Comprehensive explanations"
        )
        
        # Medical RAG controls
        st.subheader("📚 Medical Knowledge Base")
        
        # Load existing vector store on startup
        if not st.session_state.documents_loaded and not st.session_state.medical_vector_store:
            try:
                embedding_model = get_embedding_model()
                existing_store = load_existing_vector_store(embedding_model)
                if existing_store:
                    st.session_state.medical_vector_store = existing_store
                    st.session_state.documents_loaded = True
                    st.session_state.document_info = get_document_info(existing_store)
            except Exception as e:
                st.warning(f"Could not load existing vector store: {str(e)}")
        
        st.session_state.use_medical_rag = st.checkbox(
            "Enable Document Search", 
            value=st.session_state.use_medical_rag,
            help="Search through uploaded medical documents"
        )
        
        # Quick load sample cancer report
        if st.button("📄 Load Sample Cancer Report", help="Load the cancer medical report from the data folder"):
            with st.spinner("Loading sample cancer report..."):
                try:
                    vector_store, chunk_count = load_sample_cancer_report()
                    st.session_state.medical_vector_store = vector_store
                    st.session_state.documents_loaded = True
                    st.session_state.document_info = get_document_info(vector_store)
                    st.success(f"✅ Sample cancer report loaded! Created {chunk_count} knowledge segments.")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error loading sample cancer report: {str(e)}")
        
        # Document upload
        uploaded_file = st.file_uploader(
            "Upload Medical Document",
            type=['pdf', 'txt', 'docx'],
            help="Upload medical journals, research papers, or health documents"
        )
        
        if uploaded_file and st.button(" Process Medical Document"):
            with st.spinner("Analyzing medical document..."):
                try:
                    # Create data directory if needed
                    os.makedirs("./data/temp", exist_ok=True)
                    
                    # Save uploaded file
                    file_path = f"./data/temp/{uploaded_file.name}"
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Load and process medical document
                    documents = load_documents(file_path)
                    embedding_model = get_embedding_model()
                    
                    if st.session_state.medical_vector_store:
                        # Add to existing store
                        vector_store, chunk_count = add_documents_to_existing_store(
                            documents, st.session_state.medical_vector_store, embedding_model
                        )
                        st.session_state.medical_vector_store = vector_store
                    else:
                        # Create new store
                        vector_store, chunk_count = create_vector_store(documents, embedding_model)
                        st.session_state.medical_vector_store = vector_store
                        st.session_state.documents_loaded = True
                    
                    st.session_state.document_info = get_document_info(vector_store)
                    st.success(f"✅ Medical document processed! Added {chunk_count} knowledge segments.")
                    
                    # Clean up
                    os.remove(file_path)
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error processing medical document: {str(e)}")
        
        # Document management
        if st.session_state.documents_loaded and st.session_state.medical_vector_store:
            st.info(f" **Knowledge Base Status:**")
            doc_info = st.session_state.document_info
            st.write(f"• Documents: {doc_info.get('documents', 0)}")
            st.write(f"• Total Chunks: {doc_info.get('total_chunks', 0)}")
            
            if doc_info.get('sources'):
                with st.expander("📋 View Loaded Documents"):
                    for source in doc_info['sources']:
                        st.write(f"• {source}")
            
            # Test RAG functionality
            if st.button("🧪 Test RAG Functionality"):
                with st.spinner("Testing RAG functionality..."):
                    test_results = test_rag_functionality(st.session_state.medical_vector_store)
                    if test_results['status'] == 'success':
                        st.success("✅ RAG functionality working correctly!")
                        with st.expander("View Test Results"):
                            for query, result in test_results['test_results'].items():
                                st.write(f"**Query:** {query}")
                                st.write(f"**Status:** {result['status']}")
                                if result['status'] == 'success':
                                    st.write(f"**Documents Found:** {result['documents_found']}")
                                    st.write(f"**Sample:** {result['sample_content']}")
                                else:
                                    st.write(f"**Error:** {result['message']}")
                                st.write("---")
                    else:
                        st.error(f"❌ RAG test failed: {test_results['message']}")
            
            # Clear documents
            if st.button(" Clear All Medical Documents", type="secondary"):
                clear_vector_store()
                st.session_state.medical_vector_store = None
                st.session_state.documents_loaded = False
                st.session_state.document_info = {"documents": 0, "sources": [], "total_chunks": 0}
                st.success("✅ Medical documents cleared!")
                st.rerun()
        
        # Medical web search controls
        st.subheader("Medical Research")
        st.session_state.use_medical_web_search = st.checkbox(
            "Enable Latest Research Search",
            value=st.session_state.use_medical_web_search,
            help="Search for current medical research and information"
        )
        
        # Clear chat button
        st.divider()
        if st.button(" Clear Medical Chat History", use_container_width=True):
            st.session_state.medical_messages = []
            st.rerun()
    
    # Main medical chat interface
    if not GROQ_API_KEY:
        st.error("""
        🔧 **Configuration Required**
        
        Please set up your Groq API key to use MediAssist AI:
        
        1. Visit [Groq Console](https://console.groq.com/keys)
        2. Create a free account and get your API key
        3. Set environment variable: `GROQ_API_KEY=your_key_here`
        4. Restart the application
        """)
        return
    
    # Display medical chat messages
    for message in st.session_state.medical_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Medical chat input
    chat_model = get_medical_model()
    
    if prompt := st.chat_input("Ask about medical information, research, or health topics..."):
        # Add user message to medical chat history
        st.session_state.medical_messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display medical response
        with st.chat_message("assistant", avatar="🏥"):
            with st.spinner(" Researching medical information..."):
                response = get_medical_chat_response(
                    chat_model=chat_model,
                    messages=st.session_state.medical_messages,
                    system_prompt=MEDICAL_SYSTEM_PROMPT,
                    response_mode=st.session_state.medical_response_mode,
                    use_rag=st.session_state.use_medical_rag,
                    vector_store=st.session_state.medical_vector_store,
                    use_web_search=st.session_state.use_medical_web_search
                )
                st.markdown(response)
        
        # Add medical response to history
        st.session_state.medical_messages.append({"role": "assistant", "content": response})

def main():
    """Main application with medical-focused navigation"""
    # Navigation
    with st.sidebar:
        
        
        page = st.radio(
            "Navigation:",
            ["Medical Chat", "Instructions"],
            index=0
        )
    
    # Route to appropriate medical page
    if page == "Instructions":
        medical_instructions_page()
    else:
        medical_chat_page()

if __name__ == "__main__":
    main()
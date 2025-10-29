import os
import shutil
import logging
from typing import List, Dict, Any, Optional
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from models.embeddings import get_embedding_model
from config.config import CHROMA_PERSIST_DIR

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_documents(file_path: str) -> List[Document]:
    """
    Enhanced document loading with better error handling and preprocessing
    Supports PDF, DOCX, and TXT files with medical document optimization
    """
    try:
        logger.info(f"Loading document: {file_path}")
        
        # Validate file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Get file size
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise ValueError("File is empty")
        
        # Choose appropriate loader based on file extension
        if file_path.lower().endswith('.pdf'):
            loader = PyPDFLoader(file_path)
            logger.info("Using PyPDFLoader for PDF document")
        elif file_path.lower().endswith('.docx'):
            loader = Docx2txtLoader(file_path)
            logger.info("Using Docx2txtLoader for DOCX document")
        elif file_path.lower().endswith('.txt'):
            loader = TextLoader(file_path, encoding='utf-8')
            logger.info("Using TextLoader for TXT document")
        else:
            raise ValueError("Unsupported file format. Please upload PDF, DOCX, or TXT files.")
        
        # Load documents
        documents = loader.load()
        
        if not documents:
            raise ValueError("No content could be extracted from the document")
        
        # Preprocess documents for medical content
        processed_docs = preprocess_medical_documents(documents, file_path)
        
        logger.info(f"Successfully loaded {len(processed_docs)} document chunks from {file_path}")
        return processed_docs
        
    except Exception as e:
        logger.error(f"Error loading medical document {file_path}: {str(e)}")
        raise Exception(f"Error loading medical document: {str(e)}")

def preprocess_medical_documents(documents: List[Document], file_path: str) -> List[Document]:
    """
    Preprocess documents for better medical content extraction
    Removes noise, enhances medical terminology, and improves readability
    """
    processed_docs = []
    
    for doc in documents:
        # Clean the content
        cleaned_content = clean_medical_text(doc.page_content)
        
        # Skip empty or very short content
        if len(cleaned_content.strip()) < 50:
            continue
        
        # Create new document with cleaned content
        processed_doc = Document(
            page_content=cleaned_content,
            metadata={
                **doc.metadata,
                'source': os.path.basename(file_path),
                'file_path': file_path,
                'processed': True,
                'content_length': len(cleaned_content)
            }
        )
        processed_docs.append(processed_doc)
    
    return processed_docs

def clean_medical_text(text: str) -> str:
    """
    Clean and normalize medical text for better processing
    Removes common PDF artifacts and improves readability
    """
    import re
    
    # Remove excessive whitespace and normalize
    text = re.sub(r'\s+', ' ', text)
    
    # Remove common PDF artifacts
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\{\}\"\'\/\@\#\$\%\&\*\+\=\<\>\|\\]', '', text)
    
    # Fix common medical text issues
    text = re.sub(r'(\d+)\s*mg', r'\1 mg', text)  # Fix dosage formatting
    text = re.sub(r'(\d+)\s*ml', r'\1 ml', text)  # Fix volume formatting
    text = re.sub(r'(\d+)\s*%', r'\1%', text)     # Fix percentage formatting
    
    # Remove page numbers and headers/footers (common in medical documents)
    text = re.sub(r'Page \d+ of \d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    
    return text.strip()

def create_vector_store(documents: List[Document], embedding_model, collection_name: str = "medical_docs") -> tuple:
    """
    Enhanced vector store creation with optimized chunking for medical documents
    Uses medical-specific text splitting strategies for better context preservation
    """
    try:
        logger.info(f"Creating vector store with {len(documents)} documents")
        
        if not documents:
            raise ValueError("No documents provided for vector store creation")
        
        # Medical-optimized text splitter
        # Larger chunks for medical context, with smart separators
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,  # Increased for medical context
            chunk_overlap=300,  # Increased overlap for better continuity
            separators=[
                "\n\n\n",  # Major section breaks
                "\n\n",    # Paragraph breaks
                "\n",      # Line breaks
                ". ",      # Sentence endings
                "! ",      # Exclamations
                "? ",      # Questions
                "; ",      # Semicolons
                ", ",      # Commas
                " ",       # Spaces
                ""         # Character level
            ],
            length_function=len,
            is_separator_regex=False
        )
        
        # Split documents into chunks
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} text chunks from {len(documents)} documents")
        
        # Validate chunks
        valid_chunks = []
        for i, chunk in enumerate(chunks):
            if len(chunk.page_content.strip()) >= 100:  # Minimum meaningful content
                # Add chunk metadata
                chunk.metadata.update({
                    'chunk_id': i,
                    'chunk_size': len(chunk.page_content),
                    'collection': collection_name
                })
                valid_chunks.append(chunk)
            else:
                logger.warning(f"Skipping chunk {i} - too short ({len(chunk.page_content)} chars)")
        
        if not valid_chunks:
            raise ValueError("No valid chunks created from documents")
        
        logger.info(f"Using {len(valid_chunks)} valid chunks for vector store")
        
        # Create vector store with persistence
        vector_store = Chroma.from_documents(
            documents=valid_chunks,
            embedding=embedding_model,
            persist_directory=CHROMA_PERSIST_DIR,
            collection_name=collection_name
        )
        
        # Persist the vector store
        vector_store.persist()
        
        logger.info(f"Vector store created successfully with {len(valid_chunks)} chunks")
        return vector_store, len(valid_chunks)
        
    except Exception as e:
        logger.error(f"Error creating medical vector store: {str(e)}")
        raise Exception(f"Error creating medical vector store: {str(e)}")

def load_existing_vector_store(embedding_model, collection_name: str = "medical_docs") -> Optional[Chroma]:
    """
    Load existing vector store if it exists
    """
    try:
        if os.path.exists(CHROMA_PERSIST_DIR):
            vector_store = Chroma(
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=embedding_model,
                collection_name=collection_name
            )
            
            # Test if collection has documents
            test_results = vector_store.similarity_search("test", k=1)
            if test_results:
                logger.info(f"Loaded existing vector store with collection: {collection_name}")
                return vector_store
            else:
                logger.info("No documents found in existing vector store")
                return None
        else:
            logger.info("No existing vector store found")
            return None
            
    except Exception as e:
        logger.error(f"Error loading existing vector store: {str(e)}")
        return None

def query_medical_knowledge(query: str, vector_store, k: int = 4, similarity_threshold: float = 0.7) -> List[Document]:
    """
    Enhanced query processing with better similarity search and context retrieval
    Uses multiple search strategies for comprehensive medical information retrieval
    """
    try:
        if not vector_store:
            logger.warning("No vector store available for query")
            return []
        
        logger.info(f"Querying medical knowledge: '{query[:50]}...'")
        
        # Preprocess query for better medical search
        processed_query = preprocess_medical_query(query)
        
        # Multiple search strategies for comprehensive results
        all_results = []
        
        # 1. Standard similarity search
        try:
            standard_results = vector_store.similarity_search(processed_query, k=k)
            all_results.extend(standard_results)
            logger.info(f"Standard search returned {len(standard_results)} results")
        except Exception as e:
            logger.warning(f"Standard search failed: {str(e)}")
        
        # 2. Similarity search with scores for filtering
        try:
            scored_results = vector_store.similarity_search_with_score(processed_query, k=k*2)
            # Filter by similarity threshold
            filtered_results = [doc for doc, score in scored_results if score >= similarity_threshold]
            all_results.extend(filtered_results)
            logger.info(f"Scored search returned {len(filtered_results)} results above threshold {similarity_threshold}")
        except Exception as e:
            logger.warning(f"Scored search failed: {str(e)}")
        
        # 3. MMR (Maximum Marginal Relevance) search for diversity
        try:
            mmr_results = vector_store.max_marginal_relevance_search(processed_query, k=k, fetch_k=k*2)
            all_results.extend(mmr_results)
            logger.info(f"MMR search returned {len(mmr_results)} results")
        except Exception as e:
            logger.warning(f"MMR search failed: {str(e)}")
        
        # Remove duplicates and rank by relevance
        unique_results = remove_duplicate_documents(all_results)
        ranked_results = rank_medical_documents(unique_results, query)
        
        # Return top k results
        final_results = ranked_results[:k]
        
        logger.info(f"Final query returned {len(final_results)} unique medical documents")
        return final_results
        
    except Exception as e:
        logger.error(f"Error querying medical knowledge: {str(e)}")
        raise Exception(f"Error querying medical knowledge: {str(e)}")

def preprocess_medical_query(query: str) -> str:
    """
    Preprocess query for better medical document retrieval
    Expands medical terms and improves search effectiveness
    """
    import re
    
    # Clean and normalize query
    processed_query = re.sub(r'\s+', ' ', query.strip())
    
    # Medical term expansions (basic)
    medical_expansions = {
        'cancer': 'cancer tumor malignancy neoplasm',
        'diabetes': 'diabetes mellitus blood sugar glucose',
        'heart': 'cardiac cardiovascular heart',
        'lung': 'pulmonary respiratory lung',
        'brain': 'cerebral neurological brain',
        'treatment': 'treatment therapy medication drug',
        'symptoms': 'symptoms signs clinical presentation',
        'diagnosis': 'diagnosis diagnostic test'
    }
    
    # Add expanded terms
    expanded_query = processed_query
    for term, expansion in medical_expansions.items():
        if term.lower() in processed_query.lower():
            expanded_query += f" {expansion}"
    
    return expanded_query

def remove_duplicate_documents(documents: List[Document]) -> List[Document]:
    """
    Remove duplicate documents based on content similarity
    """
    unique_docs = []
    seen_content = set()
    
    for doc in documents:
        # Create a hash of the content for comparison
        content_hash = hash(doc.page_content.strip())
        
        if content_hash not in seen_content:
            seen_content.add(content_hash)
            unique_docs.append(doc)
    
    return unique_docs

def rank_medical_documents(documents: List[Document], query: str) -> List[Document]:
    """
    Rank documents by relevance to medical query
    """
    def calculate_relevance_score(doc: Document, query: str) -> float:
        score = 0.0
        content = doc.page_content.lower()
        query_terms = query.lower().split()
        
        # Term frequency scoring
        for term in query_terms:
            if term in content:
                score += content.count(term) * 0.1
        
        # Medical term bonus
        medical_terms = ['diagnosis', 'treatment', 'symptoms', 'patient', 'clinical', 'medical', 'therapy']
        for term in medical_terms:
            if term in content:
                score += 0.5
        
        # Source credibility bonus
        source = doc.metadata.get('source', '').lower()
        if any(credible in source for credible in ['medical', 'clinical', 'research', 'study']):
            score += 1.0
        
        return score
    
    # Calculate scores and sort
    scored_docs = [(doc, calculate_relevance_score(doc, query)) for doc in documents]
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    return [doc for doc, score in scored_docs]

def format_medical_context(relevant_docs: List[Document]) -> str:
    """
    Enhanced formatting of medical documents for context
    Provides better structure and readability for AI responses
    """
    if not relevant_docs:
        return ""
    
    logger.info(f"Formatting context from {len(relevant_docs)} medical documents")
    
    context = "\n\n📚 **Relevant Medical Information from Your Documents:**\n"
    
    for i, doc in enumerate(relevant_docs, 1):
        # Extract source information
        source = doc.metadata.get('source', 'Medical Document')
        page = doc.metadata.get('page', 'Unknown')
        chunk_size = doc.metadata.get('chunk_size', len(doc.page_content))
        
        # Format the content snippet
        content = doc.page_content.strip()
        if len(content) > 500:
            content = content[:500] + "..."
        
        # Add source header
        context += f"\n**📄 Source {i}** ({source}"
        if page != 'Unknown':
            context += f", Page {page}"
        context += f", {chunk_size} chars):\n"
        
        # Add content with proper formatting
        context += f"{content}\n"
        
        # Add separator
        if i < len(relevant_docs):
            context += "\n---\n"
    
    context += "\n\n*Note: This information is from your uploaded medical documents and should be verified with current medical guidelines.*\n"
    
    return context

def get_document_info(vector_store) -> Dict[str, Any]:
    """
    Get information about loaded documents in the vector store
    """
    try:
        if not vector_store:
            return {"documents": 0, "sources": [], "total_chunks": 0}
        
        # Get all documents (this might be expensive for large stores)
        all_docs = vector_store.similarity_search("", k=1000)  # Get many docs
        
        sources = set()
        total_chunks = len(all_docs)
        
        for doc in all_docs:
            source = doc.metadata.get('source', 'Unknown')
            sources.add(source)
        
        return {
            "documents": len(sources),
            "sources": list(sources),
            "total_chunks": total_chunks
        }
        
    except Exception as e:
        logger.error(f"Error getting document info: {str(e)}")
        return {"documents": 0, "sources": [], "total_chunks": 0, "error": str(e)}

def add_documents_to_existing_store(new_documents: List[Document], vector_store, embedding_model) -> tuple:
    """
    Add new documents to an existing vector store
    """
    try:
        logger.info(f"Adding {len(new_documents)} new documents to existing vector store")
        
        # Process new documents
        processed_docs = []
        for doc in new_documents:
            processed_doc = preprocess_medical_documents([doc], doc.metadata.get('file_path', 'unknown'))[0]
            processed_docs.append(processed_doc)
        
        # Create text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=300,
            separators=["\n\n\n", "\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
        )
        
        # Split new documents
        new_chunks = text_splitter.split_documents(processed_docs)
        
        # Add chunks to existing vector store
        vector_store.add_documents(new_chunks)
        vector_store.persist()
        
        logger.info(f"Successfully added {len(new_chunks)} new chunks to vector store")
        return vector_store, len(new_chunks)
        
    except Exception as e:
        logger.error(f"Error adding documents to existing store: {str(e)}")
        raise Exception(f"Error adding documents to existing store: {str(e)}")

def clear_vector_store() -> bool:
    """
    Enhanced vector store clearing with better error handling
    """
    try:
        if os.path.exists(CHROMA_PERSIST_DIR):
            shutil.rmtree(CHROMA_PERSIST_DIR)
            logger.info("Medical vector store cleared successfully")
            return True
        else:
            logger.info("No vector store found to clear")
            return True
    except Exception as e:
        logger.error(f"Error clearing medical vector store: {str(e)}")
        raise Exception(f"Error clearing medical vector store: {str(e)}")

def load_sample_cancer_report() -> tuple:
    """
    Load the sample cancer medical report from the data folder
    This function specifically handles the existing PDF in the data directory
    """
    try:
        sample_pdf_path = "./data/sample_cancer_medical_report.pdf"
        
        if not os.path.exists(sample_pdf_path):
            raise FileNotFoundError(f"Sample cancer report not found at {sample_pdf_path}")
        
        logger.info(f"Loading sample cancer medical report: {sample_pdf_path}")
        
        # Load the document
        documents = load_documents(sample_pdf_path)
        
        if not documents:
            raise ValueError("No content could be extracted from the sample cancer report")
        
        # Create embedding model
        embedding_model = get_embedding_model()
        
        # Create vector store
        vector_store, chunk_count = create_vector_store(documents, embedding_model, "cancer_report")
        
        logger.info(f"Successfully loaded cancer report with {chunk_count} chunks")
        return vector_store, chunk_count
        
    except Exception as e:
        logger.error(f"Error loading sample cancer report: {str(e)}")
        raise Exception(f"Error loading sample cancer report: {str(e)}")

def test_rag_functionality(vector_store) -> Dict[str, Any]:
    """
    Test the RAG functionality with sample queries
    """
    try:
        if not vector_store:
            return {"status": "error", "message": "No vector store available"}
        
        test_queries = [
            "What are the symptoms of cancer?",
            "How is cancer diagnosed?",
            "What treatments are available?",
            "What is the prognosis?"
        ]
        
        results = {}
        for query in test_queries:
            try:
                docs = query_medical_knowledge(query, vector_store, k=2)
                results[query] = {
                    "status": "success",
                    "documents_found": len(docs),
                    "sample_content": docs[0].page_content[:200] + "..." if docs else "No content"
                }
            except Exception as e:
                results[query] = {
                    "status": "error",
                    "message": str(e)
                }
        
        return {
            "status": "success",
            "test_results": results,
            "vector_store_active": True
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "vector_store_active": False
        }
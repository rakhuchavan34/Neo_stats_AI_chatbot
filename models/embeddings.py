import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from config.config import EMBEDDING_MODEL

def get_embedding_model():
    """
    Get medical-optimized embedding model
    Using HuggingFace for free, local embeddings
    """
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    except Exception as e:
        raise RuntimeError(f"Failed to initialize embedding model: {str(e)}")
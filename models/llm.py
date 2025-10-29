import os
from langchain_groq import ChatGroq
from config.config import GROQ_API_KEY, GROQ_MODEL

def get_chatgroq_model(model_name=GROQ_MODEL, temperature=0.3):
    """Initialize and return the Groq chat model with medical-appropriate settings"""
    try:
        if not GROQ_API_KEY:
            raise ValueError("Groq API key not found. Please set GROQ_API_KEY in your environment variables.")
        
        groq_model = ChatGroq(
            api_key=GROQ_API_KEY,
            model=model_name,
            temperature=temperature,  # Lower temperature for more consistent medical responses
            max_tokens=1024
        )
        return groq_model
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Groq model: {str(e)}")

def get_medical_model():
    """Get medical-optimized model with conservative settings"""
    return get_chatgroq_model(temperature=0.2)
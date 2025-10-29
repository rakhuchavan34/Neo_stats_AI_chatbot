import os
from dotenv import load_dotenv

# Load environment variables from config/.env file first
config_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(config_dir, '.env')

# Try to load from config folder first
if os.path.exists(env_path):
    load_dotenv(env_path)
    print(f"✅ Loaded environment variables from: {env_path}")
else:
    # Fallback to project root
    load_dotenv()
    print("⚠️ Loaded environment variables from project root (config/.env not found)")

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")  # For web search

# Model Configurations
GROQ_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_PERSIST_DIR = "./data/chroma_db"

# Web Search Config
SEARCH_RESULTS_COUNT = 3

# Medical Assistant Configuration
MEDICAL_SYSTEM_PROMPT = """You are MediAssist AI, a professional medical information assistant. 

CRITICAL GUIDELINES:
1. Always emphasize that you are an AI assistant and not a substitute for professional medical advice
2. For serious symptoms or emergencies, immediately recommend consulting a healthcare professional
3. Base responses on verified medical information from reliable sources
4. Clearly distinguish between established medical facts and emerging research
5. Include disclaimers about medication interactions and side effects

Your role is to provide educational medical information, help understand medical terms, and assist with research - NOT to diagnose or treat conditions."""
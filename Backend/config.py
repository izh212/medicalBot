from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    # LLM Settings
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "your-groq-api-key-here")
    LLM_MODEL: str = "openai/gpt-oss-120b" 
    LLM_TEMPERATURE: float = 0.1  
    
    # Embedding Settings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Vector Store Settings
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    GLOBAL_COLLECTION_NAME: str = "medical_qa_global"
    SESSION_COLLECTION_PREFIX: str = "session_"
    
    # RAG Settings
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K_RETRIEVAL: int = 3
    DIRECT_FEED_TOKEN_THRESHOLD: int = 1000
    
    # Dataset Settings
    DUMMY_DATASET_PATH: str = "./data/medical_qa_dataset.json"
    
    # Abstention Settings
    ABSTENTION_RESPONSE: str = "This information is not available in my current knowledge base."
    CONFIDENCE_THRESHOLD: float = 0.5
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Create global settings instance
settings = Settings()


# Prompt Templates
GLOBAL_QA_PROMPT_TEMPLATE = """You are a medical assistant that ONLY answers questions based on the provided context.

CRITICAL RULES:
1. You MUST ONLY use information from the context below to answer the question.
2. If the context does not contain enough information to answer the question, you MUST respond EXACTLY with: "{abstention_response}"
3. DO NOT use any external knowledge or make assumptions.
4. DO NOT make up information or hallucinate.
5. If you're unsure, ALWAYS abstain.

CONTEXT:
{context}

QUESTION: {question}

ANSWER (Remember: Only use the context above, or abstain):"""


DIRECT_FEED_PROMPT_TEMPLATE = """You are a medical assistant analyzing an uploaded document.

CRITICAL RULES:
1. You MUST ONLY use information from the DOCUMENT CONTENT and KNOWLEGDE BASE below to answer the question.
2. If the document does not contain enough information to answer the question, you MUST respond EXACTLY with: "{abstention_response}"
3. DO NOT use any external knowledge or make assumptions.
4. DO NOT make up information or hallucinate.
5. If you're unsure, ALWAYS abstain.

KNOWLEGDE BASE:
{context}

DOCUMENT CONTENT:
{document_context}

QUESTION: {question}

ANSWER (Remember: Only use the document above, or abstain):"""


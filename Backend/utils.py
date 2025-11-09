import uuid
import logging
from typing import List
from fastapi import HTTPException, UploadFile
import tiktoken
import io
import os
from pypdf import PdfReader
from langchain.schema import Document


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)




def flatten_sources(docs: List[Document], direct_content: str = None, direct_source: str = None) -> List[dict]:
    """
    Flatten sources for frontend display.
    - docs: List of retrieved Document objects
    - direct_content / direct_source: optional direct feed document
    """
    sources = []

    if direct_content and direct_source:
        sources.append({
            "content": direct_content[:500] + "..." if len(direct_content) > 500 else direct_content,
            "source": direct_source,
            "processing_method": "direct_feed",
            "full_document": True
        })

    for doc in docs:
        sources.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "qa_index": doc.metadata.get("qa_index"),
            "processing_method": doc.metadata.get("processing_method", "knowledge_base")
        })

    return sources







def extract_text_from_file(file: UploadFile) -> str:
    """Extracts text content from various file types."""
    file.file.seek(0)
    
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    if file_extension == ".txt":
        content = file.file.read()
        return content.decode('utf-8')
    
    elif file_extension == ".pdf":
        try:
            reader = PdfReader(file.file)
            text_content = ""
            for page in reader.pages:
                text_content += page.extract_text() + "\n"
            return text_content
        except Exception as e:
            logger.error(f"PDF extraction failed for {file.filename}: {e}")
            raise HTTPException(status_code=400, detail="Could not read text from PDF file.")
    else:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type: {file_extension}. Only .txt, and .pdf, are supported."
        )





def generate_session_id() -> str:
    """Generate a unique session ID"""
    return f"session_{uuid.uuid4().hex[:12]}"


def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """
    Count the number of tokens in a text string
    
    Args:
        text: The text to count tokens for
        model: The model to use for tokenization
        
    Returns:
        Number of tokens
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except Exception as e:
        logger.warning(f"Error counting tokens with tiktoken: {e}, using word approximation")
        # Fallback to word-based approximation (roughly 1.3 tokens per word)
        return int(len(text.split()) * 1.3)



def is_abstention_response(response: str, abstention_phrase: str) -> bool:
    """
    Check if the response is an abstention
    
    Args:
        response: The LLM's response
        abstention_phrase: The expected abstention phrase
        
    Returns:
        True if the response is an abstention
    """
    return abstention_phrase.lower() in response.lower().strip()


def clean_text(text: str) -> str:
    """
    Clean and normalize text
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text.strip()


def truncate_text(text: str, max_length: int = 500) -> str:
    """
    Truncate text to a maximum length
    
    Args:
        text: Input text
        max_length: Maximum character length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def validate_question(question: str) -> tuple[bool, str]:
    """
    Validate a question before processing
    
    Args:
        question: The question to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    question = question.strip()
    
    if not question:
        return False, "Question cannot be empty"
    
    if len(question) < 3:
        return False, "Question is too short"
    
    if len(question) > 1000:
        return False, "Question is too long (max 1000 characters)"
    
    return True, ""
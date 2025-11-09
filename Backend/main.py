from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import uvicorn
import os
from datetime import datetime
import asyncio

import sys, pysqlite3
sys.modules["sqlite3"] = pysqlite3


# Import our modular components
from config import settings
from vector_store_manager import VectorStoreManager
from rag_pipeline import RAGPipeline
from utils import generate_session_id, count_tokens, logger, extract_text_from_file

# Initialize FastAPI app
app = FastAPI(
    title="Medical QA Chatbot API",
    description="Dual Vector Store RAG System with Reliable Abstention",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize managers
vector_store_manager = VectorStoreManager()
rag_pipeline = RAGPipeline(vector_store_manager)

# Global state for active sessions
active_sessions: Dict[str, dict] = {}


# Pydantic Models
class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    use_uploaded_doc: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]
    session_id: Optional[str] = None
    abstained: bool
    timestamp: str


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    file_size: int
    token_count: int
    processing_method: str
    message: str


class SessionInfo(BaseModel):
    session_id: str
    filename: str
    upload_time: str
    token_count: int
    processing_method: str


# API Endpoints

@app.on_event("startup")
async def startup_event():
    """Initialize the global knowledge base on startup"""
    logger.info("Starting Medical QA Chatbot API...")
    try:
        # Initialize global knowledge base
        vector_store_manager.initialize_global_store()
        logger.info("✓ Global knowledge base initialized successfully")
    except Exception as e:
        logger.error(f"✗ Failed to initialize global knowledge base: {e}")
        raise


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Medical QA Chatbot",
        "version": "1.0.0",
        "global_store_initialized": vector_store_manager.global_store is not None,
        "active_sessions": len(active_sessions)
    }


@app.post("/query", response_model=QueryResponse)
async def query_medical_qa(request: QueryRequest):
    """
    Main query endpoint - handles both global and session-based queries
    """
    try:
        logger.info(f"Received query: {request.question[:100]}...")

        if request.session_id:

            
            logger.info(f"Using session-based knowledge for session: {request.session_id}")
            result = rag_pipeline.query_knowledge(
                    question=request.question,
                    session_id=request.session_id
                )
            return QueryResponse(
                answer=result["answer"],
                sources=result["sources"],
                session_id=request.session_id,
                abstained=result["abstained"],
                timestamp=datetime.now().isoformat()
            )
        
        else:
            logger.info(f"Using Global knowledge for session: {request.session_id}")
            result = rag_pipeline.query_knowledge(
                    question=request.question,
                )
            return QueryResponse(
                answer=result["answer"],
                sources=result["sources"],
                session_id=request.session_id,
                abstained=result["abstained"],
                timestamp=datetime.now().isoformat()
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document and create a session-based vector store
    """
    try:
        session_id = generate_session_id()
        
        # Extract text content from the UploadFile object
        text_content = await asyncio.to_thread(
            extract_text_from_file, file
        )
        
        # Get the size of the uploaded file for the response
        await file.seek(0)
        file_size = len(await file.read())
        
        # Count tokens
        token_count = count_tokens(text_content)
        
        logger.info(f"Processing uploaded file: {file.filename} ({token_count} tokens)")
       
        
        # Determine processing method based on token count
        if token_count <= settings.DIRECT_FEED_TOKEN_THRESHOLD:
            processing_method = "direct_feed"
            logger.info(f"Using direct feed for short document ({token_count} tokens)")
            
            # Store document content for direct feeding
            active_sessions[session_id] = {
                "filename": file.filename,
                "content": text_content,
                "upload_time": datetime.now().isoformat(),
                "token_count": token_count,
                "processing_method": processing_method
            }
            
        else:
            processing_method = "rag"
            logger.info(f"Using RAG for long document ({token_count} tokens)")
            
            # Create session vector store
            vector_store_manager.create_session_store(
                session_id=session_id,
                document_text=text_content,
                filename=file.filename
            )
            
            # Store session metadata
            active_sessions[session_id] = {
                "filename": file.filename,
                "content": None,  # Not stored for RAG method
                "upload_time": datetime.now().isoformat(),
                "token_count": token_count,
                "processing_method": processing_method
            }
        
        return UploadResponse(
            session_id=session_id,
            filename=file.filename,
            file_size=file_size,
            token_count=token_count,
            processing_method=processing_method,
            message=f"Document processed successfully using {processing_method} method"
        )
        
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session_info(session_id: str):
    """
    Get information about an active session
    """
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = active_sessions[session_id]
    return SessionInfo(
        session_id=session_id,
        filename=session["filename"],
        upload_time=session["upload_time"],
        token_count=session["token_count"],
        processing_method=session["processing_method"]
    )


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a session and its associated vector store
    """
    try:
        if session_id not in active_sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # Delete vector store if it exists
        session = active_sessions[session_id]
        if session["processing_method"] == "rag":
            vector_store_manager.delete_session_store(session_id)
        
        # Remove from active sessions
        del active_sessions[session_id]
        
        logger.info(f"Session {session_id} deleted successfully")
        return {"message": "Session deleted successfully", "session_id": session_id}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions")
async def list_sessions():
    """
    List all active sessions
    """
    return {
        "active_sessions": len(active_sessions),
        "sessions": [
            {
                "session_id": sid,
                "filename": session["filename"],
                "upload_time": session["upload_time"],
                "processing_method": session["processing_method"]
            }
            for sid, session in active_sessions.items()
        ]
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
from typing import Dict, List, Optional
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.schema import Document


from config import (
    settings,
    GLOBAL_QA_PROMPT_TEMPLATE,
    DIRECT_FEED_PROMPT_TEMPLATE
)
from vector_store_manager import VectorStoreManager
from utils import (
    flatten_sources,
    logger,
    is_abstention_response,
    validate_question,
)

class RAGPipeline:
    """Handles all RAG operations with strict abstention mechanism"""
    
    def __init__(self, vector_store_manager: VectorStoreManager):
        self.vector_store_manager = vector_store_manager
        self.llm = self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize the Groq LLM"""
        logger.info(f"Initializing Groq LLM: {settings.LLM_MODEL}")
        return ChatGroq(
            groq_api_key=settings.GROQ_API_KEY,
            model_name=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
        )
    


    def _format_context(self, documents: List[Document]) -> str:
        """Format retrieved documents into context string"""
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"[Document {i}]\n{doc.page_content}\n")
        return "\n".join(context_parts)
    
    def _generate_answer(self, prompt: str) -> str:
        """
        Generate answer using LLM
        
        This is where the abstention mechanism is enforced through prompting
        """
        try:
            response = self.llm.invoke(prompt)
            answer = response.content.strip()
            return answer
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Error generating response: {str(e)}"
        

    def query_knowledge(self, question:str,  session_id:Optional[str]=None):
        is_valid, error_msg = validate_question(question)
        if not is_valid:
            return {
                "answer": f"Invalid question: {error_msg}",
                "sources": [],
                "abstained": False
            }

        if session_id:
            from main import active_sessions
            session = active_sessions[session_id]

            if session['processing_method'] == 'direct_feed':
                            
                vector_store = self.vector_store_manager.get_global_store()
                retrieved_docs = vector_store.similarity_search(
                    question,
                    k=settings.TOP_K_RETRIEVAL
                )

                if not retrieved_docs:
                    logger.warning("No relevant documents found")
                    return {
                        "answer": settings.ABSTENTION_RESPONSE,
                        "sources": [],
                        "abstained": True
                    }
                # Format context from retrieved documents
                context = self._format_context(retrieved_docs)
                document_context = session['content']

                
                # Create prompt
                prompt_template = PromptTemplate(
                    template=DIRECT_FEED_PROMPT_TEMPLATE,
                    input_variables=["context", "question", 'document_context']
                )
                
                prompt = prompt_template.format(
                    context=context,
                    question=question,
                    document_context=document_context,
                    abstention_response=settings.ABSTENTION_RESPONSE
            )
                print(prompt)
                answer = self._generate_answer(prompt)
                # answer = "Data From Short Docs"
                abstained = is_abstention_response(answer, settings.ABSTENTION_RESPONSE)
                sources = flatten_sources(retrieved_docs, direct_content=session.get("content"), direct_source=session.get("filename"))

                return {"answer": answer, "sources": sources, "abstained": abstained}
                

            if session['processing_method'] == 'rag':
                logger.info("Using combined RAG (session + global) approach")
                session_store = None
                global_store = None
                try:
                    session_store = self.vector_store_manager.get_session_store(session_id)
                    global_store = self.vector_store_manager.get_global_store()
                except Exception as e:
                    logger.error(f"Error accessing stores: {e}")

                session_docs = session_store.similarity_search(question, k=settings.TOP_K_RETRIEVAL) if session_store else []
                global_docs = global_store.similarity_search(question, k=settings.TOP_K_RETRIEVAL) if global_store else []

                if not session_docs and not global_docs:
                    logger.warning("No relevant information found in either context")
                    return {"answer": settings.ABSTENTION_RESPONSE, "sources": [], "abstained": True}

                combined_docs = session_docs + global_docs
                context = self._format_context(combined_docs)

                prompt_template = PromptTemplate(
                    template=GLOBAL_QA_PROMPT_TEMPLATE,
                    input_variables=["context", "question"]
                )

                prompt = prompt_template.format(
                    context=context,
                    question=question,
                    abstention_response=settings.ABSTENTION_RESPONSE
                )

                answer = self._generate_answer(prompt)
                # answer = "Data From Long Docs"
                abstained = is_abstention_response(answer, settings.ABSTENTION_RESPONSE)
                sources = flatten_sources(combined_docs)


                return {"answer": answer, "sources": sources, "abstained": abstained}



        else:
            logger.info(f"Querying global knowledge: {question[:100]}")
            # Retrieve relevant documents from the knowledge base
            vector_store = self.vector_store_manager.get_global_store()
            retrieved_docs = vector_store.similarity_search(
                question,
                k=settings.TOP_K_RETRIEVAL
            )

            if not retrieved_docs:
                logger.warning("No relevant documents found")
                return {
                    "answer": settings.ABSTENTION_RESPONSE,
                    "sources": [],
                    "abstained": True
                }
            # Format context from retrieved documents
            context = self._format_context(retrieved_docs)
            
            # Create prompt
            prompt_template = PromptTemplate(
                template=GLOBAL_QA_PROMPT_TEMPLATE,
                input_variables=["context", "question"]
            )
            
            prompt = prompt_template.format(
                context=context,
                question=question,
                abstention_response=settings.ABSTENTION_RESPONSE
            )
            
            # Generate answer
            answer = self._generate_answer(prompt)
            # answer = "Data From Knowledge base"
            
            # Check for abstention
            abstained = is_abstention_response(answer, settings.ABSTENTION_RESPONSE)
            
            # Format sources
            sources = flatten_sources(retrieved_docs)
            
            logger.info(f"Generated answer (abstained: {abstained})")
            
            return {
                "answer": answer,
                "sources": sources,
                "abstained": abstained
            }
                

                

            

        



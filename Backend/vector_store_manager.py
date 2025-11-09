import os
import json
from typing import Optional, List
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from config import settings
from utils import logger


class VectorStoreManager:
    """Manages dual vector stores: global and session-based"""
    
    def __init__(self):
        self.embeddings = self._initialize_embeddings()
        self.global_store: Optional[Chroma] = None
        self.session_stores: dict = {}
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
        )
    
    def _initialize_embeddings(self):
        """Initialize embedding model"""
        logger.info(f"Initializing embeddings: {settings.EMBEDDING_MODEL}")
        return HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    
    def initialize_global_store(self):
        """Initialize the global medical QA knowledge base"""
        logger.info("Initializing global knowledge base...")
        
        # Load dummy dataset
        dataset = self._load_dummy_dataset()
        
        # Convert dataset to documents (embed ANSWERS only)
        documents = self._prepare_qa_documents(dataset)
        
        # Create or load global vector store
        persist_directory = os.path.join(
            settings.CHROMA_PERSIST_DIR,
            settings.GLOBAL_COLLECTION_NAME
        )
        
        if os.path.exists(persist_directory):
            logger.info("Loading existing global vector store...")
            self.global_store = Chroma(
                collection_name=settings.GLOBAL_COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=persist_directory
            )
        else:
            logger.info("Creating new global vector store...")
            self.global_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name=settings.GLOBAL_COLLECTION_NAME,
                persist_directory=persist_directory
            )
        
        logger.info(f"✓ Global store initialized with {len(documents)} documents")
    
    def _load_dummy_dataset(self) -> List[dict]:
        """Load the dummy medical QA dataset"""
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(settings.DUMMY_DATASET_PATH), exist_ok=True)
        
        # If dataset doesn't exist, create a dummy one
        if not os.path.exists(settings.DUMMY_DATASET_PATH):
            logger.info("Creating dummy dataset...")
            dummy_data = self._create_dummy_dataset()
            with open(settings.DUMMY_DATASET_PATH, 'w') as f:
                json.dump(dummy_data, f, indent=2)
        
        with open(settings.DUMMY_DATASET_PATH, 'r') as f:
            return json.load(f)
    
    def _create_dummy_dataset(self) -> List[dict]:
        """Create a comprehensive dummy medical QA dataset"""
        return [
            {
                "question": "What are the symptoms of type 2 diabetes?",
                "answer": "Type 2 diabetes symptoms include increased thirst, frequent urination, increased hunger, unintended weight loss, fatigue, blurred vision, slow-healing sores, and frequent infections. Some people may not experience symptoms initially, which is why regular screening is important for at-risk individuals."
            },
            {
                "question": "How is high blood pressure diagnosed?",
                "answer": "High blood pressure (hypertension) is diagnosed through blood pressure measurements taken on multiple occasions. A reading of 130/80 mmHg or higher is generally considered high blood pressure. Diagnosis typically requires at least two elevated readings taken at different times to confirm hypertension."
            },
            {
                "question": "What is the treatment for asthma?",
                "answer": "Asthma treatment includes long-term control medications (such as inhaled corticosteroids) to reduce airway inflammation, and quick-relief inhalers (bronchodilators) for acute symptoms. Treatment plans are personalized and may include identifying and avoiding triggers, monitoring symptoms, and regular follow-ups with healthcare providers."
            },
            {
                "question": "What causes migraine headaches?",
                "answer": "Migraine headaches are caused by a combination of genetic and environmental factors. Common triggers include hormonal changes, certain foods and drinks, stress, sensory stimuli, sleep changes, physical factors, weather changes, and certain medications. The exact mechanism involves changes in brain activity affecting nerve signals, chemicals, and blood vessels."
            },
            {
                "question": "How do you prevent heart disease?",
                "answer": "Heart disease prevention includes maintaining a healthy diet low in saturated fats and high in fruits and vegetables, regular physical exercise (at least 150 minutes of moderate activity weekly), maintaining a healthy weight, not smoking, limiting alcohol consumption, managing stress, controlling blood pressure and cholesterol, and managing diabetes if present."
            },
            {
                "question": "What are the side effects of statins?",
                "answer": "Common side effects of statins include muscle pain and weakness (myalgia), digestive problems such as nausea or constipation, increased blood sugar levels, and elevated liver enzymes. Rare but serious side effects include rhabdomyolysis (severe muscle breakdown) and liver damage. Most people tolerate statins well, and benefits typically outweigh risks."
            },
            {
                "question": "When should you see a doctor for a fever?",
                "answer": "You should see a doctor for a fever if: temperature is 103°F (39.4°C) or higher, fever lasts more than 3 days, accompanied by severe headache, unusual skin rash, unusual sensitivity to light, stiff neck, mental confusion, persistent vomiting, difficulty breathing, chest pain, or severe abdominal pain. For infants under 3 months with any fever, seek immediate medical attention."
            },
            {
                "question": "What is the difference between Type 1 and Type 2 diabetes?",
                "answer": "Type 1 diabetes is an autoimmune condition where the body doesn't produce insulin, typically developing in childhood or young adulthood. Type 2 diabetes occurs when the body becomes resistant to insulin or doesn't produce enough, usually developing in adults due to lifestyle factors. Type 1 requires insulin therapy, while Type 2 can often be managed with lifestyle changes and oral medications initially."
            },
            {
                "question": "How much sleep do adults need?",
                "answer": "Most adults need 7-9 hours of sleep per night for optimal health. Sleep needs can vary slightly between individuals, but consistently getting less than 7 hours is associated with increased risk of chronic conditions including obesity, diabetes, cardiovascular disease, and decreased immune function. Quality of sleep is as important as quantity."
            },
            {
                "question": "What are the warning signs of a stroke?",
                "answer": "Stroke warning signs include sudden numbness or weakness of face, arm, or leg (especially on one side), sudden confusion or trouble speaking or understanding speech, sudden trouble seeing in one or both eyes, sudden trouble walking, dizziness, or loss of balance or coordination, and sudden severe headache with no known cause. Remember FAST: Face drooping, Arm weakness, Speech difficulty, Time to call emergency services."
            },
            {
                "question": "How is pneumonia treated?",
                "answer": "Pneumonia treatment depends on the type and severity. Bacterial pneumonia is treated with antibiotics, viral pneumonia may require antiviral medications, and fungal pneumonia needs antifungal medications. Supportive care includes rest, fluids, fever reducers, and cough medicine. Severe cases may require hospitalization for oxygen therapy, IV fluids, and respiratory therapy."
            },
            {
                "question": "What causes high cholesterol?",
                "answer": "High cholesterol is caused by a combination of factors including diet high in saturated and trans fats, lack of physical activity, obesity, smoking, age (risk increases with age), genetics, and certain medical conditions like diabetes, kidney disease, and hypothyroidism. Some people have familial hypercholesterolemia, a genetic condition causing very high cholesterol levels."
            },
            {
                "question": "What is the recommended screening age for colorectal cancer?",
                "answer": "The recommended age to begin colorectal cancer screening is 45 years old for average-risk individuals, according to current guidelines. People with higher risk factors (family history, inflammatory bowel disease, genetic syndromes) may need to start screening earlier. Screening options include colonoscopy, FIT tests, and other methods, continuing until age 75 for most people."
            },
            {
                "question": "How do you treat acute lower back pain?",
                "answer": "Acute lower back pain treatment includes continuing normal activities as much as possible, applying heat or cold packs, over-the-counter pain relievers (NSAIDs or acetaminophen), gentle stretching and strengthening exercises, and maintaining good posture. Most acute back pain improves within a few weeks. Seek medical attention if pain is severe, lasts more than 6 weeks, or is accompanied by numbness, weakness, or bowel/bladder problems."
            },
            {
                "question": "What are the risk factors for osteoporosis?",
                "answer": "Osteoporosis risk factors include being female, advancing age (especially over 50), family history, low body weight, smoking, excessive alcohol consumption, lack of physical activity, low calcium and vitamin D intake, certain medications (like corticosteroids), hormonal changes (menopause, low testosterone), and medical conditions affecting bone health or nutrient absorption."
            }
        ]
    
    def _prepare_qa_documents(self, dataset: List[dict]) -> List[Document]:
        """
        Convert QA pairs to documents (embedding ANSWERS only)
        
        Strategy: Embed the answer (knowledge) while storing the original question in metadata
        """
        documents = []
        for i, qa_pair in enumerate(dataset):
            # Create document with ANSWER as the main content
            doc = Document(
                page_content=qa_pair["answer"],  # This is what gets embedded
                metadata={
                    "original_question": qa_pair["question"],
                    "source": "medical_qa_dataset",
                    "qa_index": i
                }
            )
            documents.append(doc)
        
        logger.info(f"Prepared {len(documents)} QA documents (embedding answers)")
        return documents
    
    def create_session_store(
        self,
        session_id: str,
        document_text: str,
        filename: str
    ):
        """Create a session-specific vector store for an uploaded document"""
        logger.info(f"Creating session store for {session_id}...")
        
        # Split document into chunks
        chunks = self.text_splitter.split_text(document_text)
        
        # Create documents from chunks
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source": filename,
                    "session_id": session_id,
                    "chunk_index": i
                }
            )
            for i, chunk in enumerate(chunks)
        ]
        
        # Create session-specific vector store
        collection_name = f"{settings.SESSION_COLLECTION_PREFIX}{session_id}"
        persist_directory = os.path.join(
            settings.CHROMA_PERSIST_DIR,
            collection_name
        )
        
        session_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=collection_name,
            persist_directory=persist_directory
        )
        
        self.session_stores[session_id] = session_store
        logger.info(f"✓ Session store created with {len(documents)} chunks")
    
    def get_global_store(self) -> Chroma:
        """Get the global vector store"""
        if self.global_store is None:
            raise ValueError("Global store not initialized")
        return self.global_store
    
    def get_session_store(self, session_id: str) -> Chroma:
        """Get a session-specific vector store"""
        if session_id not in self.session_stores:
            # Try to load from disk
            collection_name = f"{settings.SESSION_COLLECTION_PREFIX}{session_id}"
            persist_directory = os.path.join(
                settings.CHROMA_PERSIST_DIR,
                collection_name
            )
            
            if os.path.exists(persist_directory):
                self.session_stores[session_id] = Chroma(
                    collection_name=collection_name,
                    embedding_function=self.embeddings,
                    persist_directory=persist_directory
                )
            else:
                raise ValueError(f"Session store {session_id} not found")
        
        return self.session_stores[session_id]
    
    def delete_session_store(self, session_id: str):
        """Delete a session-specific vector store"""
        logger.info(f"Deleting session store {session_id}...")
        
        # Remove from memory
        if session_id in self.session_stores:
            del self.session_stores[session_id]
        
        # Delete from disk
        collection_name = f"{settings.SESSION_COLLECTION_PREFIX}{session_id}"
        persist_directory = os.path.join(
            settings.CHROMA_PERSIST_DIR,
            collection_name
        )
        
        if os.path.exists(persist_directory):
            import shutil
            shutil.rmtree(persist_directory)
            logger.info(f"✓ Session store {session_id} deleted from disk")
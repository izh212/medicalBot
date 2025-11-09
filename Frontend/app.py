import streamlit as st
import requests
from typing import Optional, Dict

# =========================
# CONFIG
# =========================
BACKEND_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="Medical Bot", layout="wide")


# =========================
# HELPER FUNCTIONS
# =========================
def upload_to_backend(file) -> Optional[Dict]:
    """Uploads document to backend and returns session info."""
    try:
        files = {"file": (file.name, file, file.type)}
        response = requests.post(f"{BACKEND_URL}/upload", files=files, timeout=60)
        if response.status_code == 200:
            return response.json()
        st.error(f"Upload failed: {response.text}")
        return None
    except Exception as e:
        st.error(f"Upload error: {str(e)}")
        return None


def query_backend(question: str, session_id: Optional[str] = None) -> Optional[Dict]:
    """Send user question to backend."""
    try:
        payload = {"question": question}
        if session_id:
            payload["session_id"] = session_id
            payload["use_uploaded_doc"] = True

        response = requests.post(f"{BACKEND_URL}/query", json=payload, timeout=45)
        if response.status_code == 200:
            return response.json()
        st.error(f"Query failed: {response.text}")
        return None
    except Exception as e:
        st.error(f"Query error: {str(e)}")
        return None


# =========================
# SESSION INIT
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None
if "backend_session" not in st.session_state:
    st.session_state.backend_session = None


# =========================
# SIDEBAR - DOCUMENT CONTROL
# =========================
with st.sidebar:
    st.title("Document")

    uploaded_file = st.file_uploader(
        "Upload a file (txt, pdf, doc, docx)", 
        type=["txt", "pdf", "doc", "docx"]
    )

    # Handle new file upload
    if uploaded_file and (uploaded_file.name != st.session_state.uploaded_file):
        with st.spinner("Uploading document..."):
            upload_result = upload_to_backend(uploaded_file)
        
        if upload_result:
            st.session_state.uploaded_file = uploaded_file.name
            st.session_state.backend_session = upload_result["session_id"]
            st.session_state.messages = [] # Clear chat on new upload
            st.success(f"{uploaded_file.name} uploaded successfully!")
            st.info(f"Processing method: {upload_result.get('processing_method', 'auto')}")
        else:
            st.session_state.uploaded_file = None
            st.session_state.backend_session = None

    # Clear buttons
    if st.button("Clear Chat History"):
        st.session_state.messages = []

    if st.button("Remove Uploaded File"):
        st.session_state.uploaded_file = None
        st.session_state.backend_session = None
        st.session_state.messages = [] # Clear chat


# =========================
# MAIN CHAT AREA
# =========================
st.title("Medical Bot")

if st.session_state.uploaded_file:
    st.caption(f"Active document: {st.session_state.uploaded_file}")
else:
    st.caption("Using global knowledge base.")

# Display all messages from history
for message in st.session_state.messages:
    role = "You" if message["role"] == "user" else "Assistant"
    with st.chat_message(message["role"]):
        st.markdown(f"{message['content']}")
        
        sources = message.get("sources", [])
        if message["role"] == "assistant" and sources:
            with st.expander("Sources"):
                for src in sources:
                    source_name = src.get("source", "Unknown")
                    snippet = src.get("content", "")
                    st.markdown(f"- **{source_name}**: {snippet[:300]}{'...' if len(snippet) > 300 else ''}")

# =========================
# CHAT LOGIC with st.chat_input
# =========================
if user_input := st.chat_input("Ask about your document or general topic..."):
    
    # 1. Add user message to state and display it
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Get assistant response
    session_id = st.session_state.backend_session
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = query_backend(user_input, session_id)
            
            if result:
                answer = result.get("answer", "No answer received.")
                sources = result.get("sources", [])
                
                # Display assistant's answer
                st.markdown(answer)

                # Display sources immediately
                if sources:
                    with st.expander("Sources"):
                        for src in sources:
                            source_name = src.get("source", "Unknown")
                            snippet = src.get("content", "")
                            st.markdown(f"- **{source_name}**: {snippet[:300]}{'...' if len(snippet) > 300 else ''}")
                
                # 3. Add full assistant response to session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
            else:
                # Handle error
                error_message = "Error: No response received from backend."
                st.error(error_message)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
import streamlit as st
import os
from dotenv import load_dotenv
from agent import PersonalAssistant
from ingest import ingest_documents

# Load environment variables
load_dotenv()

# Initialize session state
if 'assistant' not in st.session_state:
    st.session_state.assistant = PersonalAssistant()
if 'messages' not in st.session_state:
    st.session_state.messages = []

def main():
    st.set_page_config(page_title="Personal AI Assistant", page_icon="🤖", layout="wide")
    
    # Sidebar
    with st.sidebar:
        st.title("📚 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload documents for context",
            accept_multiple_files=True,
            type=['pdf', 'txt', 'md']
        )
        
        if uploaded_files:
            if st.button("Process Documents"):
                with st.spinner("Processing documents..."):
                    file_paths = []
                    for file in uploaded_files:
                        # Save uploaded file temporarily
                        temp_path = f"temp_{file.name}"
                        with open(temp_path, "wb") as f:
                            f.write(file.getvalue())
                        file_paths.append(temp_path)
                    
                    # Process documents
                    if ingest_documents(file_paths):
                        st.session_state.assistant = PersonalAssistant()
                        st.success("Documents processed successfully!")
                    
                    # Clean up temporary files
                    for path in file_paths:
                        os.remove(path)

    # Main chat interface
    st.title("🤖 Personal AI Assistant")
    st.markdown("""
    I'm your personal AI assistant! I can:
    - Answer questions using web search
    - Help with document-specific queries
    - Manage your tasks and reminders
    - And much more!
    """)

    # Chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("What can I help you with?"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.assistant.process_query(prompt)
                
                if response["type"] == "task_list":
                    # Display tasks in a nice format
                    st.write("Here are your tasks:")
                    for i, task in enumerate(response["content"]):
                        status = "✅" if task["completed"] else "⏳"
                        st.write(f"{status} {i+1}. {task['task']}")
                        if task["deadline"]:
                            st.write(f"   Deadline: {task['deadline']}")
                else:
                    st.markdown(response["content"])
                
                # Add assistant response to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["content"]
                })

if __name__ == "__main__":
    main()

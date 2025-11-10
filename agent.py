import os
from datetime import datetime
import openai
import pinecone
from typing import Dict, Any, List
from utils import process_file, extract_text_from_url

class PersonalAssistant:
    def __init__(self, vector_store=None):
        openai.api_key = os.getenv("OPENAI_API_KEY")
        self.chat_history = []
        self.tasks = []
        self.setup_pinecone()
        
    def setup_pinecone(self):
        """Initialize Pinecone with environment variables."""
        api_key = os.getenv("PINECONE_API_KEY")
        env = os.getenv("PINECONE_ENVIRONMENT")
        if api_key and env:
            pinecone.init(api_key=api_key, environment=env)
            if "personal-assistant" not in pinecone.list_indexes():
                pinecone.create_index("personal-assistant", dimension=1536)
            self.index = pinecone.Index("personal-assistant")
        else:
            self.index = None

    def get_embedding(self, text: str) -> List[float]:
        """Get OpenAI embedding for text."""
        response = openai.embeddings.create(
            input=text,
            model="text-embedding-ada-002"
        )
        return response.data[0].embedding

    def add_to_knowledge(self, text: str, metadata: Dict = None):
        """Add text to Pinecone knowledge base."""
        if self.index:
            embedding = self.get_embedding(text)
            self.index.upsert(
                vectors=[(str(datetime.now().timestamp()), embedding, metadata or {})]
            )
    def search_knowledge(self, query: str, top_k: int = 3) -> List[Dict]:
        """Search Pinecone for relevant information."""
        if self.index:
            query_embedding = self.get_embedding(query)
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            return results.matches
        return []

    def process_query(self, query: str) -> Dict[str, Any]:
        """Process user query and return appropriate response."""
        # Check if query is task-related
        if any(keyword in query.lower() for keyword in ["remind", "task", "todo", "schedule"]):
            return self._handle_task(query)

        # Search knowledge base
        context = ""
        if self.index:
            results = self.search_knowledge(query)
            if results:
                context = "\n".join([f"Context {i+1}: {r.metadata.get('text', '')}" 
                                   for i, r in enumerate(results)])
        # Prepare conversation history
        messages = [
            {"role": "system", "content": "You are a helpful personal assistant. Use the provided context if available to answer questions accurately."}
        ]
        
        # Add chat history (last 5 exchanges)
        for msg in self.chat_history[-10:]:
            messages.append(msg)
            
        # Add current query with context
        current_msg = f"Context:\n{context}\n\nQuery: {query}" if context else query
        messages.append({"role": "user", "content": current_msg})

        try:
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                temperature=0.7,
                max_tokens=800
            )
            
            answer = response.choices[0].message.content
            
            # Update chat history
            self.chat_history.append({"role": "user", "content": query})
            self.chat_history.append({"role": "assistant", "content": answer})
            
            return {"type": "answer", "content": answer}
            
        except Exception as e:
            return {"type": "error", "content": f"An error occurred: {str(e)}"}

    def _handle_task(self, query: str) -> Dict[str, Any]:
        """Handle task-related queries."""
        if "add" in query.lower() or "create" in query.lower():
            self.tasks.append({
                'task': query,
                'created_at': datetime.now(),
                'completed': False
            })
            return {"type": "task", "content": "Task added successfully!"}
        elif "show" in query.lower() or "list" in query.lower():
            return {"type": "task_list", "content": self.tasks}
        elif "complete" in query.lower() or "done" in query.lower():
            pending_tasks = [t for t in self.tasks if not t['completed']]
            if pending_tasks:
                pending_tasks[0]['completed'] = True
                return {"type": "task", "content": "Task marked as complete!"}
        return {"type": "error", "content": "I couldn't understand the task-related command."}

import os
from typing import List, Dict
from datetime import datetime
import pinecone
import openai
from bs4 import BeautifulSoup
import requests
from PyPDF2 import PdfReader

def process_file(file_path: str) -> str:
    """Extract text from various file types."""
    try:
        if file_path.lower().endswith('.pdf'):
            reader = PdfReader(file_path)
            text = ' '.join([page.extract_text() for page in reader.pages])
            return text
        elif file_path.lower().endswith(('.txt', '.md')):
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        else:
            return "Unsupported file format"
    except Exception as e:
        print(f"Error processing file: {e}")
        return ""

def extract_text_from_url(url: str) -> str:
    """Extract text content from a URL."""
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'html.parser')
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        return soup.get_text(separator=' ', strip=True)
    except Exception as e:
        print(f"Error extracting text from URL: {e}")
        return ""

def init_pinecone(index_name: str = "personal-assistant") -> None:
    """Initialize Pinecone and ensure index exists."""
    api_key = os.getenv("PINECONE_API_KEY")
    environment = os.getenv("PINECONE_ENVIRONMENT")
    if not api_key or not environment:
        raise ValueError("PINECONE_API_KEY and PINECONE_ENVIRONMENT must be set")
    
    pinecone.init(api_key=api_key, environment=environment)
    
    # Create index if it doesn't exist (OpenAI embeddings are 1536 dimensions)
    if index_name not in pinecone.list_indexes():
        pinecone.create_index(index_name, dimension=1536, metric="cosine")

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of texts using OpenAI's API."""
    return [
        openai.embeddings.create(input=text, model="text-embedding-ada-002").data[0].embedding 
        for text in texts
    ]

def upsert_to_pinecone(texts: List[str], index_name: str = "personal-assistant") -> None:
    """Split texts into chunks and upsert their embeddings to Pinecone."""
    # Ensure Pinecone is initialized
    init_pinecone(index_name)
    
    # Get the Pinecone index
    index = pinecone.Index(index_name)
    
    # Create embeddings and upsert to Pinecone
    embeddings = embed_texts(texts)
    vectors = [(str(i), embedding, {"text": text}) 
              for i, (text, embedding) in enumerate(zip(texts, embeddings))]
    
    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch)

def query_pinecone(query: str, top_k: int = 5, index_name: str = "personal-assistant") -> List[Dict]:
    """Query Pinecone with embedded query text."""
    # Get query embedding
    query_embedding = embed_texts([query])[0]
    
    # Query Pinecone
    index = pinecone.Index(index_name)
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    # Return matches with their metadata
    return [
        {"score": match.score, "text": match.metadata["text"]}
        for match in results.matches
    ]

class TaskManager:
    def __init__(self):
        self.tasks = []

    def add_task(self, task: str, deadline: str = None):
        self.tasks.append({
            'task': task,
            'deadline': deadline,
            'created_at': datetime.now(),
            'completed': False
        })

    def mark_completed(self, task_index: int):
        if 0 <= task_index < len(self.tasks):
            self.tasks[task_index]['completed'] = True

    def get_tasks(self):
        return self.tasks

    def get_pending_tasks(self):
        return [task for task in self.tasks if not task['completed']]
        return [task for task in self.tasks if not task['completed']]

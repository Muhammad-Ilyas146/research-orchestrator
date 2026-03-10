import chromadb
from chromadb.config import Settings
import uuid

class MemoryStore:
    def __init__(self, persist_directory=".chroma"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name="research_memory")

    def add_memory(self, session_id: str, content: str, source: str = "general"):
        """Stores a piece of information tied to a specific session."""
        doc_id = str(uuid.uuid4())
        self.collection.add(
            documents=[content],
            metadatas=[{"session_id": session_id, "source": source}],
            ids=[doc_id]
        )
        return doc_id

    def get_memories(self, session_id: str, query: str = None, n_results: int = 5):
        """Retrieves memories for a session, optionally filtered by a specific query semantic search."""
        if self.collection.count() == 0:
            return []
            
        where = {"session_id": session_id}
        
        if query:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where
            )
            return results["documents"][0] if results["documents"] else []
        else:
            # If no query, just get all docs for this session
            results = self.collection.get(where=where)
            return results["documents"]

# Global singleton
memory_store = MemoryStore()

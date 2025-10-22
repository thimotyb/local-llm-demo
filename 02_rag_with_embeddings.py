"""
RAG (Retrieval Augmented Generation) Demo with Ollama
======================================================
This script demonstrates how to ground LLM responses with local documents using:
1. Document loading and chunking
2. Creating embeddings with Ollama
3. Storing embeddings in a vector database (ChromaDB)
4. Semantic search and retrieval
5. Context-aware generation (RAG)
"""

import ollama
import chromadb
from pathlib import Path
import json


class DocumentRAG:
    """Simple RAG system using Ollama embeddings and ChromaDB"""

    def __init__(self, collection_name="documents", embedding_model="nomic-embed-text"):
        """Initialize the RAG system"""
        self.embedding_model = embedding_model
        self.llm_model = "llama3.2"

        # Initialize ChromaDB
        self.chroma_client = chromadb.Client()

        # Create or get collection
        try:
            self.collection = self.chroma_client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"Created new collection: {collection_name}")
        except Exception:
            self.collection = self.chroma_client.get_collection(name=collection_name)
            print(f"Using existing collection: {collection_name}")

    def chunk_text(self, text, chunk_size=500, overlap=50):
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []

        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)

        return chunks

    def load_documents(self, directory="sample_docs"):
        """Load all text documents from a directory"""
        doc_path = Path(directory)
        documents = []

        if not doc_path.exists():
            print(f"Directory {directory} not found!")
            return documents

        # Load .txt and .md files
        for file_path in doc_path.glob("*.txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                documents.append({
                    'content': content,
                    'source': str(file_path.name),
                    'type': 'txt'
                })

        for file_path in doc_path.glob("*.md"):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                documents.append({
                    'content': content,
                    'source': str(file_path.name),
                    'type': 'md'
                })

        print(f"Loaded {len(documents)} documents")
        return documents

    def create_embeddings(self, text):
        """Generate embeddings using Ollama"""
        response = ollama.embeddings(
            model=self.embedding_model,
            prompt=text
        )
        return response['embedding']

    def add_documents(self, documents):
        """Process and add documents to the vector store"""
        print("\nProcessing documents...")

        all_chunks = []
        all_metadatas = []
        all_ids = []

        for doc_idx, doc in enumerate(documents):
            # Chunk the document
            chunks = self.chunk_text(doc['content'])
            print(f"  {doc['source']}: {len(chunks)} chunks")

            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadatas.append({
                    'source': doc['source'],
                    'chunk_index': chunk_idx,
                    'type': doc['type']
                })
                all_ids.append(f"{doc_idx}_{chunk_idx}")

        # Create embeddings for all chunks
        print(f"\nCreating embeddings for {len(all_chunks)} chunks...")
        all_embeddings = []

        for i, chunk in enumerate(all_chunks):
            if i % 10 == 0:
                print(f"  Progress: {i}/{len(all_chunks)}")
            embedding = self.create_embeddings(chunk)
            all_embeddings.append(embedding)

        # Add to collection
        print("\nAdding to vector database...")
        self.collection.add(
            embeddings=all_embeddings,
            documents=all_chunks,
            metadatas=all_metadatas,
            ids=all_ids
        )

        print(f"Successfully added {len(all_chunks)} chunks to database")

    def search(self, query, n_results=3):
        """Search for relevant document chunks"""
        # Create embedding for query
        query_embedding = self.create_embeddings(query)

        # Search in collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        return results

    def generate_with_context(self, query, n_results=3):
        """Generate answer using retrieved context (RAG)"""
        # Retrieve relevant documents
        print(f"\nSearching for relevant context...")
        results = self.search(query, n_results=n_results)

        if not results['documents'][0]:
            print("No relevant documents found.")
            return None

        # Prepare context from retrieved documents
        context_parts = []
        print(f"\nRetrieved {len(results['documents'][0])} relevant chunks:")

        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            print(f"  {i+1}. {metadata['source']} (similarity: {1-distance:.3f})")
            context_parts.append(f"[Source: {metadata['source']}]\n{doc}")

        context = "\n\n".join(context_parts)

        # Create prompt with context
        prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {query}

Answer:"""

        # Generate response
        print("\nGenerating response...")
        response = ollama.generate(
            model=self.llm_model,
            prompt=prompt
        )

        return {
            'answer': response['response'],
            'sources': [m['source'] for m in results['metadatas'][0]],
            'context': context
        }


def demo_basic_rag():
    """Demonstrate basic RAG functionality"""
    print("="*60)
    print("RAG WITH EMBEDDINGS DEMO")
    print("="*60)

    # Initialize RAG system
    print("\nInitializing RAG system...")
    rag = DocumentRAG(collection_name="demo_docs")

    # Load documents
    print("\nLoading documents from 'sample_docs' directory...")
    documents = rag.load_documents("sample_docs")

    if not documents:
        print("\nNo documents found. Please create sample documents first.")
        print("Run the script that creates sample documents.")
        return

    # Add documents to vector store
    rag.add_documents(documents)

    # Example queries
    queries = [
        "What are the benefits of using local LLMs?",
        "How does RAG work?",
        "What is Ollama?",
    ]

    print("\n" + "="*60)
    print("RUNNING QUERIES WITH RAG")
    print("="*60)

    for query in queries:
        print("\n" + "-"*60)
        print(f"QUERY: {query}")
        print("-"*60)

        result = rag.generate_with_context(query, n_results=2)

        if result:
            print(f"\nANSWER:\n{result['answer']}")
            print(f"\nSOURCES: {', '.join(set(result['sources']))}")

        input("\nPress Enter to continue to next query...")


def demo_interactive_rag():
    """Interactive RAG demo where user can ask questions"""
    print("="*60)
    print("INTERACTIVE RAG DEMO")
    print("="*60)

    # Initialize RAG system
    print("\nInitializing RAG system...")
    rag = DocumentRAG(collection_name="demo_docs")

    # Check if documents are already loaded
    count = rag.collection.count()
    print(f"Found {count} chunks in the database.")

    if count == 0:
        print("\nLoading documents...")
        documents = rag.load_documents("sample_docs")
        if documents:
            rag.add_documents(documents)
        else:
            print("No documents to load!")
            return

    print("\n" + "="*60)
    print("You can now ask questions about the documents.")
    print("Type 'quit' or 'exit' to stop.")
    print("="*60)

    while True:
        query = input("\nYour question: ").strip()

        if query.lower() in ['quit', 'exit', 'q']:
            break

        if not query:
            continue

        result = rag.generate_with_context(query, n_results=3)

        if result:
            print(f"\nAnswer:\n{result['answer']}")
            print(f"\nSources: {', '.join(set(result['sources']))}")


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        demo_interactive_rag()
    else:
        demo_basic_rag()


if __name__ == "__main__":
    main()

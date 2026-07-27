import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables (like OPENAI_API_KEY)
load_dotenv()

class Retriever:
    def __init__(self, model="text-embedding-3-small"):
        """
        Initializes the Retriever using OpenAI embeddings.
        Make sure OPENAI_API_KEY is set in your environment.
        """
        self.client = OpenAI()
        self.model = model
        self.documents = []
        self.embeddings = []

    def embed_texts(self, texts):
        """
        Calls OpenAI API to generate embeddings for a list of texts.
        """
        response = self.client.embeddings.create(
            input=texts,
            model=self.model
        )
        return [item.embedding for item in response.data]

    def add_documents(self, chunks):
        """
        Adds document chunks to the retriever's memory and computes their embeddings.
        `chunks` should be a list of dictionaries with 'text' and 'source' keys.
        """
        if not chunks:
            print("No documents to add.")
            return

        print(f"Generating embeddings for {len(chunks)} chunks...")
        self.documents.extend(chunks)
        
        texts = [chunk['text'] for chunk in chunks]
        
        # In a real system, you'd batch this to avoid API limits.
        # Here we just send them all if it's a small number.
        new_embeddings = self.embed_texts(texts)
        self.embeddings.extend(new_embeddings)
        print("Embeddings generated and stored in memory.")

    def search(self, query, top_k=3):
        """
        Embeds the query, calculates cosine similarity against all stored embeddings,
        and returns the top-K most similar document chunks.
        """
        if not self.documents:
            return []

        # 1. Embed the query
        query_embedding = self.embed_texts([query])[0]
        
        # 2. Compute Cosine Similarity
        # cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))
        # OpenAI embeddings are normalized to length 1, so dot product is sufficient.
        query_vec = np.array(query_embedding)
        doc_vecs = np.array(self.embeddings)
        
        similarities = np.dot(doc_vecs, query_vec)
        
        # 3. Get top-K indices
        # argsort sorts ascending, so we take the last `top_k` and reverse
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                "score": similarities[idx],
                "text": self.documents[idx]["text"],
                "source": self.documents[idx]["source"]
            })
            
        return results

if __name__ == "__main__":
    # Simple test
    r = Retriever()
    r.add_documents([
        {"text": "The quick brown fox jumps over the lazy dog.", "source": "test1.txt"},
        {"text": "A totally unrelated sentence about space travel.", "source": "test2.txt"}
    ])
    res = r.search("What did the fox do?")
    print(f"Top result: {res[0]['source']} with score {res[0]['score']:.4f}")

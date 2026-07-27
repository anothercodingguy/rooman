import sys
from document_processor import load_and_chunk_documents
from retriever import Retriever
from agent import ResearchAgent

def main():
    print("==================================================")
    print("   Research Agent (with Citations) - Initializing   ")
    print("==================================================")
    
    # 1. Load documents
    print("\n[1/3] Loading documents from 'data/'...")
    chunks = load_and_chunk_documents("data")
    if not chunks:
        print("Error: No documents found in the 'data' directory. Please add some .txt files.")
        sys.exit(1)
    print(f"      Loaded {len(chunks)} document chunks.")

    # 2. Initialize Retriever and generate embeddings
    print("\n[2/3] Initializing knowledge base and embeddings...")
    try:
        retriever = Retriever()
        retriever.add_documents(chunks)
    except Exception as e:
        print(f"\nError initializing Retriever. Did you set your OPENAI_API_KEY?")
        print(f"Details: {e}")
        sys.exit(1)

    # 3. Initialize Agent
    print("\n[3/3] Initializing Research Agent...")
    try:
        agent = ResearchAgent()
    except Exception as e:
        print(f"\nError initializing Agent.")
        print(f"Details: {e}")
        sys.exit(1)
        
    print("\n==================================================")
    print("   Agent Ready! Ask a question (or type 'quit').  ")
    print("==================================================\n")

    # Interactive Loop
    while True:
        try:
            user_input = input("\n> You: ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input.strip():
                continue
                
            print("\n  Thinking (retrieving & synthesizing)...")
            
            # Step A: Retrieve relevant context
            # We fetch top 3 most relevant chunks
            top_chunks = retriever.search(user_input, top_k=3)
            
            # Step B: Generate Answer
            answer = agent.answer_question(user_input, top_chunks)
            
            print(f"\n> Agent:\n{answer}\n")
            
            # (Optional) Print sources used for debugging/transparency
            print("  ---")
            print("  [Sources retrieved for this answer: " + ", ".join(set([c['source'] for c in top_chunks])) + "]")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\n[!] An error occurred: {e}")

if __name__ == "__main__":
    main()

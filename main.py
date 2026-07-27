import sys
import os
import argparse
from document_processor import load_and_chunk_documents
from retriever import Retriever
from agent import ResearchAgent

def run_question(query, retriever, agent):
    print(f"\n> Question: {query}")
    print("  Thinking (retrieving & synthesizing)...")
    
    top_chunks = retriever.search(query, top_k=3)
    answer = agent.answer_question(query, top_chunks)
    
    print(f"\n> Agent:\n{answer}")
    print("  ---")
    print("  [Sources retrieved for this answer: " + ", ".join(set([c['source'] for c in top_chunks])) + "]\n")

def main():
    parser = argparse.ArgumentParser(description="Research Agent (with Citations)")
    parser.add_argument("--batch", action="store_true", help="Run batch evaluation using questions.txt")
    args = parser.parse_args()

    print("==================================================")
    print("   Research Agent (with Citations) - Initializing   ")
    print("==================================================")
    
    # 1. Load documents
    print("\n[1/3] Loading documents from 'data/'...")
    chunks = load_and_chunk_documents("data")
    if not chunks:
        print("Error: No documents found in the 'data' directory. Please add some .txt or .md files.")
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
    print("   Agent Ready!")
    print("==================================================\n")

    if args.batch:
        print("--- Running Batch Evaluation from questions.txt ---")
        if not os.path.exists("questions.txt"):
            print("Error: questions.txt file not found.")
            sys.exit(1)
            
        with open("questions.txt", "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            
        for line in lines:
            # Strip question numbering if present e.g. "1. What is..." -> "What is..."
            q = line.split(". ", 1)[-1] if ". " in line[:4] else line
            run_question(q, retriever, agent)
            
        print("==================================================")
        print("   Batch Evaluation Complete!                     ")
        print("==================================================")
    else:
        print("Ask a question (or type 'quit').\n")
        # Interactive Loop
        while True:
            try:
                user_input = input("> You: ")
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not user_input.strip():
                    continue
                    
                run_question(user_input, retriever, agent)
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"\n[!] An error occurred: {e}")

if __name__ == "__main__":
    main()

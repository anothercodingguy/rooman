import os

def load_and_chunk_documents(data_dir="data", chunk_size=500):
    """
    Reads all text files in the given directory and splits them into chunks.
    This simple implementation splits by paragraphs and then groups them.
    """
    chunks = []
    
    if not os.path.exists(data_dir):
        print(f"Warning: Directory '{data_dir}' not found.")
        return chunks
        
    for filename in os.listdir(data_dir):
        if not (filename.endswith(".txt") or filename.endswith(".md")):
            continue
            
        filepath = os.path.join(data_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Split by double newline (paragraphs)
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        
        current_chunk_text = ""
        for p in paragraphs:
            if len(current_chunk_text) + len(p) > chunk_size and current_chunk_text:
                chunks.append({
                    "text": current_chunk_text.strip(),
                    "source": filename
                })
                current_chunk_text = p
            else:
                current_chunk_text += "\n" + p if current_chunk_text else p
                
        if current_chunk_text:
            chunks.append({
                "text": current_chunk_text.strip(),
                "source": filename
            })
            
    return chunks

if __name__ == "__main__":
    docs = load_and_chunk_documents()
    print(f"Loaded {len(docs)} chunks.")
    for idx, d in enumerate(docs):
        print(f"\n--- Chunk {idx + 1} from {d['source']} ---")
        print(d['text'][:100] + "...")


from modules.pdf_loader import extract_multiple_pdfs
from modules.chunking import create_chunks
from modules.embeddings import generate_embeddings
from modules.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store
)

pdf_path = input("Enter PDF path: ")

with open(pdf_path, "rb") as pdf:
    pages = extract_multiple_pdfs([pdf])

chunks = create_chunks(pages)

texts = [chunk["text"] for chunk in chunks]

print("\nGenerating embeddings...")
embeddings = generate_embeddings(texts)

print("Creating FAISS index...")
index = create_vector_store(embeddings)

print("Saving vector database...")
save_vector_store(index, chunks)

print("Loading saved vector database...")
loaded_index, loaded_chunks = load_vector_store()

if loaded_index is not None:
    print("\nPersistence test successful!")
    print("Saved chunks:", len(loaded_chunks))
    print("FAISS vectors:", loaded_index.ntotal)
else:
    print("Persistence test failed.")

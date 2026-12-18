
from modules.pdf_loader import extract_multiple_pdfs
from modules.chunking import create_chunks
from modules.embeddings import (
    generate_embeddings,
    generate_query_embedding
)
from modules.vector_store import (
    create_vector_store,
    search_vector_store
)

pdf_path = input("Enter PDF path: ")

with open(pdf_path, "rb") as pdf:
    pages = extract_multiple_pdfs([pdf])

chunks = create_chunks(pages)

texts = [chunk["text"] for chunk in chunks]

print("\nGenerating embeddings...")
embeddings = generate_embeddings(texts)

print("Creating FAISS vector database...")
index = create_vector_store(embeddings)

question = input("\nAsk a question about your PDF: ")

query_embedding = generate_query_embedding(question)

scores, indices = search_vector_store(
    index, query_embedding, top_k=3
)

print("\nMost relevant results:")

for rank, idx in enumerate(indices, start=1):
    if idx == -1:
        continue

    chunk = chunks[idx]

    print(f"\nResult {rank}")
    print("Similarity score:", round(float(scores[rank - 1]), 4))
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Text:", chunk["text"])

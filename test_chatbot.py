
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
from modules.chatbot import generate_answer


pdf_path = input("Enter PDF path: ")

with open(pdf_path, "rb") as pdf:
    pages = extract_multiple_pdfs([pdf])

chunks = create_chunks(pages)

texts = [chunk["text"] for chunk in chunks]

print("\nGenerating embeddings...")
embeddings = generate_embeddings(texts)

print("Creating FAISS database...")
index = create_vector_store(embeddings)

question = input("\nAsk CampusGPT a question: ")

query_embedding = generate_query_embedding(question)

scores, indices = search_vector_store(
    index, query_embedding, top_k=3
)

retrieved_chunks = [
    chunks[idx]
    for idx in indices
    if idx != -1
]

print("\nGenerating answer...")

answer = generate_answer(question, retrieved_chunks)

print("\n========== CampusGPT Answer ==========")
print(answer)
print("======================================")


from modules.pdf_loader import extract_multiple_pdfs
from modules.chunking import create_chunks
from modules.embeddings import generate_embeddings

pdf_path = input("Enter PDF path: ")

with open(pdf_path, "rb") as pdf:
    pages = extract_multiple_pdfs([pdf])

chunks = create_chunks(pages)

texts = [chunk["text"] for chunk in chunks]

print("\nGenerating Gemini embeddings...")

embeddings = generate_embeddings(texts)

print("\nEmbedding generation successful!")
print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0]))
print("First embedding sample:", embeddings[0][:5])

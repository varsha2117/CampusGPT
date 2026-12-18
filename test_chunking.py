
from modules.pdf_loader import extract_multiple_pdfs
from modules.chunking import create_chunks

pdf_path = input("Enter PDF path: ")

with open(pdf_path, "rb") as pdf:
    pages = extract_multiple_pdfs([pdf])

chunks = create_chunks(pages)

print("\nChunking successful!")
print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:3], start=1):
    print(f"\nChunk {i}")
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Text:", chunk["text"][:300])

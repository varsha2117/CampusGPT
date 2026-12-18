
from modules.pdf_loader import extract_multiple_pdfs

print("CampusGPT PDF Loader Test")

pdf_path = input("Enter the full path of a PDF file: ")

with open(pdf_path, "rb") as pdf:
    pages = extract_multiple_pdfs([pdf])

print("\nPDF extraction successful!")
print("Total pages extracted:", len(pages))

for page in pages[:2]:
    print(f"\nPage {page['page']}:")
    print(page["text"][:500])

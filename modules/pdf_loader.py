
from pypdf import PdfReader
from io import BytesIO


def extract_text_from_pdf(pdf_file):
    """
    Extract text from an uploaded PDF file.
    Returns text along with page numbers.
    """

    reader = PdfReader(pdf_file)
    pages_data = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages_data.append({
                "page": page_number,
                "text": text.strip()
            })

    return pages_data


def extract_multiple_pdfs(uploaded_files):
    """
    Extract text from multiple uploaded PDF files.
    """

    all_pages = []

    for pdf_file in uploaded_files:
        pdf_file.seek(0)
        pages = extract_text_from_pdf(pdf_file)

        for page in pages:
            page["source"] = pdf_file.name
            all_pages.append(page)

    return all_pages


def create_chunks(pages_data, chunk_size=150, overlap=30):
    """
    Split extracted PDF text into overlapping chunks.
    Preserve page number and source PDF for citations.
    """
    chunks = []

    for page in pages_data:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"],
                    "source": page["source"]
                })

            start += chunk_size - overlap

    return chunks

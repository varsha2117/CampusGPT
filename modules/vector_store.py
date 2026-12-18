
import faiss
import numpy as np
import os
import json

def create_vector_store(embeddings):
    """
    Create a FAISS index using text embeddings.
    """
    vectors = np.array(embeddings, dtype="float32")

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    return index


def search_vector_store(index, query_embedding, top_k=3):
    """
    Retrieve the most relevant chunks for a question.
    """
    query_vector = np.array(
        [query_embedding], dtype="float32"
    )

    faiss.normalize_L2(query_vector)

    scores, indices = index.search(query_vector, top_k)

    return scores[0], indices[0]
def save_vector_store(index, chunks, directory="vector_db"):
    """
    Save FAISS index and PDF chunk metadata.
    """
    os.makedirs(directory, exist_ok=True)

    faiss.write_index(
        index,
        os.path.join(directory, "campus.index")
    )

    with open(
        os.path.join(directory, "chunks.json"),
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)


def load_vector_store(directory="vector_db"):
    """
    Load previously saved FAISS index and chunks.
    """
    index_path = os.path.join(directory, "campus.index")
    chunks_path = os.path.join(directory, "chunks.json")

    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        return None, None

    index = faiss.read_index(index_path)

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return index, chunks

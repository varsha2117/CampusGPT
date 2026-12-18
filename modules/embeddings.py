
import time

from config import client, EMBEDDING_MODEL


def generate_embeddings(texts, max_retries=4):
    """Generate document embeddings with retry handling."""

    for attempt in range(max_retries):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config={
                    "task_type": "RETRIEVAL_DOCUMENT"
                }
            )

            return [
                item.values
                for item in response.embeddings
            ]

        except Exception as e:

            error_message = str(e)

            temporary_error = any(
                code in error_message
                for code in [
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "INTERNAL"
                ]
            )

            if not temporary_error or attempt == max_retries - 1:
                raise

            time.sleep(2 ** (attempt + 1))


def generate_query_embedding(question, max_retries=4):
    """Generate question embeddings with retry handling."""

    for attempt in range(max_retries):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=question,
                config={
                    "task_type": "RETRIEVAL_QUERY"
                }
            )

            return response.embeddings[0].values

        except Exception as e:

            error_message = str(e)

            temporary_error = any(
                code in error_message
                for code in [
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "INTERNAL"
                ]
            )

            if not temporary_error or attempt == max_retries - 1:
                raise

            time.sleep(2 ** (attempt + 1))


from config import client, GEMINI_MODEL

try:
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents="Reply with exactly: CampusGPT connection successful."
    )

    print("SUCCESS!")
    print(response.text)

except Exception as e:
    print("Gemini connection failed.")
    print("Error:", e)


from modules.database import (
    initialize_database,
    create_conversation,
    save_message,
    get_conversations,
    get_messages
)

print("Testing CampusGPT SQLite Database...")

# Initialize database
initialize_database()

# Create a conversation
conversation_id = create_conversation(
    "Campus LAN Messenger Questions"
)

# Save messages
save_message(
    conversation_id,
    "user",
    "What is Campus LAN Messenger with Groups?"
)

save_message(
    conversation_id,
    "assistant",
    "It is a real-time campus communication system."
)

# Retrieve conversations
conversations = get_conversations()

print("\nDatabase initialized successfully!")
print("Total conversations:", len(conversations))

# Retrieve messages
messages = get_messages(conversation_id)

print("\nConversation history:")

for message in messages:
    print(f"\n{message['role'].upper()}: {message['content']}")
    print("Time:", message['created_at'])
    print("Sources:", message.get('sources', []))
print("\nSQLite database test completed!")

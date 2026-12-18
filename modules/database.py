
import sqlite3
import uuid
import json
from datetime import datetime


DATABASE_PATH = "campusgpt.db"


def get_connection():
    return sqlite3.connect(DATABASE_PATH)


def initialize_database():
    """Create tables and safely update existing databases."""

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id)
            REFERENCES conversations(conversation_id)
        )
    """)

    # Check whether the sources_json column already exists.
    cursor.execute("PRAGMA table_info(messages)")
    columns = [column[1] for column in cursor.fetchall()]

    # Add the column without deleting existing messages.
    if "sources_json" not in columns:
        cursor.execute("""
            ALTER TABLE messages
            ADD COLUMN sources_json TEXT DEFAULT '[]'
        """)

    connection.commit()
    connection.close()


def create_conversation(title="New Chat"):
    """Create a new conversation."""

    conversation_id = str(uuid.uuid4())
    created_at = datetime.now().isoformat(timespec="seconds")

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO conversations
        (conversation_id, title, created_at)
        VALUES (?, ?, ?)
    """, (conversation_id, title, created_at))

    connection.commit()
    connection.close()

    return conversation_id


def save_message(conversation_id, role, content, sources=None):
    """Save a chat message and its PDF source metadata."""

    created_at = datetime.now().isoformat(timespec="seconds")

    sources_json = json.dumps(sources or [])

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO messages
        (conversation_id, role, content, created_at, sources_json)
        VALUES (?, ?, ?, ?, ?)
    """, (
        conversation_id,
        role,
        content,
        created_at,
        sources_json
    ))

    connection.commit()
    connection.close()


def get_conversations():
    """Retrieve all conversations, newest first."""

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT conversation_id, title, created_at
        FROM conversations
        ORDER BY created_at DESC
    """)

    conversations = cursor.fetchall()
    connection.close()

    return conversations


def get_messages(conversation_id):
    """Retrieve messages, including their saved PDF sources."""

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT role, content, created_at, sources_json
        FROM messages
        WHERE conversation_id = ?
        ORDER BY message_id ASC
    """, (conversation_id,))

    rows = cursor.fetchall()
    connection.close()

    messages = []

    for role, content, created_at, sources_json in rows:
        try:
            sources = json.loads(sources_json or "[]")
        except (json.JSONDecodeError, TypeError):
            sources = []

        messages.append({
            "role": role,
            "content": content,
            "created_at": created_at,
            "sources": sources
        })

    return messages

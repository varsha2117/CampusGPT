
import streamlit as st

# RAG evaluation
from modules.evaluator import (
    load_evaluation_questions,
    evaluate_retrieval,
    evaluate_answers
)

# PDF processing
from modules.pdf_loader import extract_multiple_pdfs
from modules.chunking import create_chunks

# Gemini embeddings
from modules.embeddings import (
    generate_embeddings,
    generate_query_embedding
)

# FAISS vector database
from modules.vector_store import (
    create_vector_store,
    search_vector_store,
    save_vector_store,
    load_vector_store
)

# Gemini chatbot
from modules.chatbot import generate_answer

# SQLite database
from modules.database import (
    initialize_database,
    create_conversation,
    save_message,
    get_conversations,
    get_messages
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CampusGPT",
    page_icon="🎓",
    layout="wide"
)


def load_css():
    """Load custom CSS styling."""

    try:
        with open("assets/style.css", "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )
    except FileNotFoundError:
        st.warning("Custom CSS file not found.")


load_css()
initialize_database()


# ==================================================
# 2. SESSION STATE INITIALIZATION
# ==================================================

if "index" not in st.session_state:
    saved_index, saved_chunks = load_vector_store()

    st.session_state.index = saved_index
    st.session_state.chunks = saved_chunks or []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==================================================
# 3. CHAT FUNCTIONS
# ==================================================

def start_new_chat():
    """Create a new conversation."""

    conversation_id = create_conversation("New Chat")

    st.session_state.conversation_id = conversation_id
    st.session_state.messages = []


def load_chat(conversation_id):
    """Load an existing conversation with PDF sources."""

    st.session_state.conversation_id = conversation_id

    stored_messages = get_messages(conversation_id)

    st.session_state.messages = [
        {
            "role": message["role"],
            "content": message["content"],
            "sources": message.get("sources", [])
        }
        for message in stored_messages
    ]


def process_question(question):
    """Process a question using the RAG pipeline."""

    if st.session_state.index is None:
        st.warning("Please upload and process your PDFs first.")
        return

    if not question or not question.strip():
        return

    question = question.strip()

    # Create conversation if required
    if st.session_state.conversation_id is None:
        start_new_chat()

    # Save user question
    user_message = {
        "role": "user",
        "content": question,
        "sources": []
    }

    st.session_state.messages.append(user_message)

    save_message(
        st.session_state.conversation_id,
        "user",
        question
    )

    answer = ""
    sources = []

    try:

        # Generate query embedding
        query_embedding = generate_query_embedding(question)

        # Retrieve relevant chunks
        scores, indices = search_vector_store(
            st.session_state.index,
            query_embedding,
            top_k=3
        )

        retrieved_chunks = [
            st.session_state.chunks[int(idx)]
            for idx in indices
            if idx != -1
            and 0 <= idx < len(st.session_state.chunks)
        ]

        # Collect unique PDF source references
        seen_sources = set()

        for chunk in retrieved_chunks:

            source_name = chunk.get("source", "Unknown PDF")
            page_number = chunk.get("page", "Unknown")

            source_key = (source_name, page_number)

            if source_key not in seen_sources:

                seen_sources.add(source_key)

                sources.append({
                    "source": source_name,
                    "page": page_number
                })

        # Previous conversation history
        chat_history = st.session_state.messages[:-1]

        # Generate answer
        if retrieved_chunks:

            answer = generate_answer(
                question,
                retrieved_chunks,
                chat_history
            )

        else:

            answer = (
                "I couldn't find that information "
                "in the uploaded PDF(s)."
            )

    except Exception as e:

        answer = (
            "Sorry, I encountered an error while generating "
            f"your answer: {e}"
        )

    # Save assistant response and PDF sources
    assistant_message = {
        "role": "assistant",
        "content": answer,
        "sources": sources
    }

    st.session_state.messages.append(assistant_message)

    save_message(
        st.session_state.conversation_id,
        "assistant",
        answer,
        sources
    )


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🎓 CampusGPT")
    st.caption("AI-Powered PDF Assistant")

    st.divider()

    # ----------------------------------------------
    # PDF UPLOAD
    # ----------------------------------------------

    st.header("📚 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader"
    )

    if st.button(
        "⚙️ Process PDFs",
        use_container_width=True,
        key="process_pdfs_btn"
    ):

        if uploaded_files:

            try:

                with st.spinner("Processing your PDFs..."):

                    pages = extract_multiple_pdfs(uploaded_files)

                    chunks = create_chunks(pages)

                    if not chunks:

                        st.error(
                            "No readable text found in the uploaded PDFs."
                        )

                    else:

                        texts = [
                            chunk["text"]
                            for chunk in chunks
                        ]

                        embeddings = generate_embeddings(texts)

                        index = create_vector_store(embeddings)

                        save_vector_store(index, chunks)

                        st.session_state.index = index
                        st.session_state.chunks = chunks

                        # Clear old evaluation results
                        st.session_state.pop(
                            "retrieval_results", None
                        )

                        st.session_state.pop(
                            "answer_results", None
                        )

                        st.success("PDFs processed successfully!")

                        st.write("Pages extracted:", len(pages))
                        st.write("Chunks created:", len(chunks))

            except Exception as e:

                st.error(f"PDF processing error: {e}")

        else:

            st.warning("Please upload at least one PDF.")

    st.divider()

    # ----------------------------------------------
    # CHAT HISTORY
    # ----------------------------------------------

    st.header("💬 Chat History")

    if st.button(
        "➕ New Chat",
        use_container_width=True,
        key="new_chat_btn"
    ):

        start_new_chat()
        st.rerun()

    conversations = get_conversations()

    if conversations:

        for conversation_id, title, created_at in conversations:

            if st.button(
                title,
                key=f"chat_{conversation_id}",
                use_container_width=True
            ):

                load_chat(conversation_id)
                st.rerun()

    else:

        st.caption("No previous conversations.")

    st.divider()

    # ----------------------------------------------
    # DATABASE STATUS
    # ----------------------------------------------

    st.header("📊 Database Status")

    if st.session_state.index is not None:

        st.success("FAISS database loaded")

        st.write(
            "Total vectors:",
            st.session_state.index.ntotal
        )

    else:

        st.info("No PDFs processed yet.")

    st.divider()

    # ----------------------------------------------
    # RAG EVALUATION
    # ----------------------------------------------

    st.header("🧪 RAG Evaluation")

    if st.button(
        "Run Evaluation",
        use_container_width=True,
        key="run_evaluation_btn"
    ):

        if st.session_state.index is None:

            st.warning("Please process a PDF first.")

        else:

            try:

                with st.spinner("Evaluating CampusGPT..."):

                    questions = load_evaluation_questions()

                    # Retrieval evaluation
                    retrieval_results = evaluate_retrieval(
                        st.session_state.index,
                        st.session_state.chunks,
                        questions,
                        top_k=3
                    )

                    # Generate answers for evaluation
                    answer_test_results = []

                    for item in questions:

                        question = item["question"]

                        query_embedding = generate_query_embedding(
                            question
                        )

                        scores, indices = search_vector_store(
                            st.session_state.index,
                            query_embedding,
                            top_k=3
                        )

                        retrieved_chunks = [
                            st.session_state.chunks[int(idx)]
                            for idx in indices
                            if idx != -1
                            and 0 <= idx < len(st.session_state.chunks)
                        ]

                        if retrieved_chunks:

                            generated_answer = generate_answer(
                                question,
                                retrieved_chunks,
                                []
                            )

                        else:

                            generated_answer = (
                                "I couldn't find that information "
                                "in the uploaded PDF(s)."
                            )

                        answer_test_results.append({
                            "question": question,
                            "generated_answer": generated_answer
                        })

                    # AI answer evaluation
                    answer_results = evaluate_answers(
                        answer_test_results,
                        questions
                    )

                    st.session_state.retrieval_results = retrieval_results
                    st.session_state.answer_results = answer_results

                    st.success("Evaluation completed successfully!")

            except Exception as e:

                st.error(f"Evaluation error: {e}")

    # ----------------------------------------------
    # RETRIEVAL RESULTS
    # ----------------------------------------------

    if "retrieval_results" in st.session_state:

        retrieval = st.session_state.retrieval_results

        st.subheader("📊 Retrieval Evaluation")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Tests",
            retrieval["total_tests"]
        )

        col2.metric(
            "Passed",
            retrieval["passed"]
        )

        col3.metric(
            "Retrieval Pass Rate",
            f'{retrieval["retrieval_accuracy"]}%'
        )

        st.subheader("🎯 Advanced Retrieval Metrics")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            f'Precision@{retrieval["k"]}',
            f'{retrieval["precision_at_k"] * 100:.2f}%'
        )

        metric2.metric(
            f'Recall@{retrieval["k"]}',
            f'{retrieval["recall_at_k"] * 100:.2f}%'
        )

        metric3.metric(
            "Mean Reciprocal Rank (MRR)",
            f'{retrieval["mrr"]:.4f}'
        )

        st.subheader("📝 Question-wise Retrieval Results")

        for result in retrieval["results"]:

            with st.expander(
                f'{result["status"]}: {result["question"]}'
            ):

                st.write(
                    "**Expected keywords:**",
                    ", ".join(result["expected_keywords"])
                )

                st.write(
                    "**Matched keywords:**",
                    ", ".join(result["matched_keywords"])
                )

                st.write(
                    "**Keyword coverage:**",
                    f'{result["keyword_score"]}%'
                )

                st.divider()

                st.write("**Relevant PDF Pages:**")

                st.write([
                    f'{page["source"]} - Page {page["page"]}'
                    for page in result["relevant_pages"]
                ])

                st.write("**Retrieved PDF Pages:**")

                st.write([
                    f'{page["source"]} - Page {page["page"]}'
                    for page in result["retrieved_pages"]
                ])

                st.write(
                    "**Precision@K:**",
                    f'{result["precision_at_k"] * 100:.2f}%'
                )

                st.write(
                    "**Recall@K:**",
                    f'{result["recall_at_k"] * 100:.2f}%'
                )

                st.write(
                    "**Reciprocal Rank:**",
                    f'{result["reciprocal_rank"]:.4f}'
                )

    # ----------------------------------------------
    # AI ANSWER RESULTS
    # ----------------------------------------------

    if "answer_results" in st.session_state:

        answers = st.session_state.answer_results

        st.subheader("🤖 AI Answer Evaluation")

        col1, col2 = st.columns(2)

        col1.metric(
            "Questions Evaluated",
            answers["total_tests"]
        )

        col2.metric(
            "Average Answer Score",
            f'{answers["average_score"]}/10'
        )

        for result in answers["results"]:

            with st.expander(
                f'⭐ Score: {result["score"]}/10 - {result["question"]}'
            ):

                st.write("**Expected Answer:**")
                st.write(result["expected_answer"])

                st.write("**Generated Answer:**")
                st.write(result["generated_answer"])

                st.write("**AI Evaluation Feedback:**")
                st.write(result["feedback"])


# ==================================================
# 5. MAIN PAGE
# ==================================================

if not st.session_state.messages:

    st.markdown("""
    <div style="
        text-align:center;
        padding:35px 20px;
        border-radius:24px;
        background:linear-gradient(
            135deg,
            rgba(109,40,217,0.22),
            rgba(34,211,238,0.08)
        );
        border:1px solid rgba(167,139,250,0.25);
        margin-bottom:25px;
    ">
        <div style="font-size:55px;">🎓</div>
        <h1>CampusGPT</h1>
        <p style="font-size:17px;color:#cbd5e1;">
            Your intelligent academic companion.
        </p>
        <p style="font-size:13px;color:#a5b4c9;">
            Upload • Understand • Ask • Learn
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.index is not None:

        st.success(
            f"📚 Knowledge base ready — "
            f"{st.session_state.index.ntotal} chunks indexed."
        )

    else:

        st.info("📄 Upload your academic PDF from the sidebar.")

    st.subheader("✨ What would you like to explore?")

    suggestions = [
        (
            "📖",
            "Summarize my PDF",
            "Give me a summary of this document."
        ),
        (
            "🔍",
            "Important concepts",
            "Explain the important concepts in this document."
        ),
        (
            "💡",
            "Explain simply",
            "Explain the main topic in simple words."
        ),
        (
            "📝",
            "Exam preparation",
            "Generate important exam questions from this document."
        )
    ]

    columns = st.columns(4)

    for i, (emoji, title, prompt) in enumerate(suggestions):

        with columns[i]:

            st.markdown(
                f"""
                <div style="
                    background:rgba(28,32,64,0.75);
                    border:1px solid rgba(167,139,250,0.25);
                    border-radius:15px;
                    padding:16px 10px;
                    min-height:110px;
                    text-align:center;
                ">
                    <div style="font-size:28px;">{emoji}</div>
                    <div style="
                        font-weight:650;
                        color:#e9d5ff;
                        margin-top:8px;
                    ">{title}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                "Try this",
                key=f"suggestion_{i}",
                use_container_width=True
            ):

                st.session_state.pending_question = prompt
                st.rerun()


# ==================================================
# 6. CHAT HISTORY DISPLAY
# ==================================================

st.divider()
st.subheader("💬 Your Conversation")

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display saved PDF sources
        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander("📚 View PDF Sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"""
                        **📄 {source['source']}**

                        Page: {source['page']}
                        """
                    )

                    st.divider()


# ==================================================
# 7. SINGLE CHAT INPUT
# ==================================================

question = st.chat_input(
    "Ask CampusGPT anything about your documents...",
    key="campusgpt_chat_input"
)

# Handle suggested questions
if st.session_state.pending_question:

    question = st.session_state.pending_question
    st.session_state.pending_question = None


# ==================================================
# 8. RAG QUESTION ANSWERING
# ==================================================

if question:

    if st.session_state.index is None:

        st.warning("Please upload and process your PDFs first.")

    else:

        with st.spinner("✨ CampusGPT is thinking..."):

            process_question(question)

        st.rerun()

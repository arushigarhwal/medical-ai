import os
import numpy as np
from PIL import Image as PILImage
import streamlit as st
from sentence_transformers import SentenceTransformer, util
from agno.agent import Agent
from agno.models.google import Gemini
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.media import Image as AgnoImage


# ======================================================
# ⚙️ Environment Setup
# ======================================================
GOOGLE_API_KEY = "AIzaSyCtvTcO-4T-C4ZjlKgPokx_pN4JZCH_kWs"
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

if not GOOGLE_API_KEY:
    raise ValueError("⚠️ Missing Google API key. Please configure it.")


# ======================================================
# 🔍 Semantic Retrieval / RAG
# ======================================================
class EmbeddingManager:
    """Lightweight semantic retriever for RAG-style Q&A."""
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        # Force CPU device to avoid meta tensor issues
        self.embedder = SentenceTransformer(model_name, device="cpu")

        self.chunks = []
        self.embeddings = None

    def index_text(self, text, chunk_size=400):
        """Split text into chunks and compute embeddings."""
        self.chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        if not self.chunks:
            return
        self.embeddings = self.embedder.encode(self.chunks, convert_to_tensor=True)

    def retrieve(self, query, top_k=3):
        """Return most semantically similar chunks."""
        if self.embeddings is None:
            return ""
        q_emb = self.embedder.encode(query, convert_to_tensor=True)
        cos_scores = util.pytorch_cos_sim(q_emb, self.embeddings)[0]
        top_results = np.argsort(-cos_scores)[:top_k]
        return "\n\n".join([self.chunks[int(i)] for i in top_results])


# ======================================================
# 🧠 Agent Initialization
# ======================================================
medical_agent = Agent(
    model=Gemini(id="gemini-2.0-flash-exp"),
    tools=[DuckDuckGoTools()],
    markdown=True,
)

qna_agent = Agent(
    model=Gemini(id="gemini-2.0-flash-exp"),
    markdown=True,
)


# ======================================================
# 🩺 Core Prompts
# ======================================================
analysis_prompt = """
You are a medical report parser that reads the uploaded image
and produces a structured analysis with the following sections:

1️⃣ Extracted Table
   - Copy the table or data exactly as shown.

2️⃣ Key Findings
   - Highlight abnormal or critical parameters.

3️⃣ Summary
   - Summarize the overall health observations.

4️⃣ Contextual Insights
   - Provide short medical reasoning in plain language.
"""


# ======================================================
# 🩻 Image Analysis
# ======================================================
def analyze_medical_image(image_path: str):
    image = PILImage.open(image_path)
    w, h = image.size
    new_w = 512
    new_h = int(512 * h / w) if w != 0 else h
    resized = image.resize((new_w, new_h))

    temp_path = "temp_resized.png"
    resized.save(temp_path)

    agno_img = AgnoImage(filepath=temp_path)
    try:
        response = medical_agent.run(analysis_prompt, images=[agno_img])
        return response.content
    except Exception as e:
        return f"⚠️ Error during analysis: {e}"
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ======================================================
# 💬 Q&A Function
# ======================================================
def generate_qna(report_context, conversation, user_question, retrieved_context):
    conversation_log = "\n".join(
        [f"User: {q}\nAI: {a}" for q, a in conversation]
    )

    qna_prompt = f"""
You are a senior medical assistant with access to the report and semantic retrieval.

--- Retrieved Context (from RAG layer) ---
{retrieved_context}

--- Report Context ---
{report_context}

--- Conversation History ---
{conversation_log}

--- User Question ---
{user_question}

Answer clearly, in markdown, and avoid disclaimers unless necessary.
    """

    try:
        response = qna_agent.run(qna_prompt)
        return response.content
    except Exception as e:
        return f"⚠️ Q&A error: {e}"


# ======================================================
# 🎨 Streamlit UI
# ======================================================
st.set_page_config(page_title="🩺 AI Medical Report Assistant", layout="wide")

st.title("🩺 AI Medical Report Analyzer + Chat Assistant")
st.markdown("""
Upload a **medical report image (X-ray, MRI, lab scan, etc.)**  
The AI will extract structured information and then let you **chat with your report** using contextual understanding.
""")

st.sidebar.header("📤 Upload Section")
uploaded_file = st.sidebar.file_uploader(
    "Upload a medical image (JPG, PNG, BMP, GIF)",
    type=["jpg", "jpeg", "png", "bmp", "gif"]
)

# Initialize session state
if "analysis_report" not in st.session_state:
    st.session_state.analysis_report = None
if "conversation" not in st.session_state:
    st.session_state.conversation = []
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = EmbeddingManager()

# ======================================================
# 🧾 Step 1: Analyze Button
# ======================================================
if uploaded_file:
    st.image(uploaded_file, caption="📸 Uploaded Image", use_container_width=True)

    if st.button("🧠 Analyze Medical Image"):
        with st.spinner("Analyzing image with Gemini..."):
            temp_path = f"temp_input.{uploaded_file.type.split('/')[-1]}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            report = analyze_medical_image(temp_path)
            os.remove(temp_path)

            st.session_state.analysis_report = report
            st.session_state.knowledge_base.index_text(report)

            st.success("✅ Analysis complete!")
            st.subheader("📋 Structured Medical Report")
            st.markdown(report, unsafe_allow_html=True)

# ======================================================
# 💬 Step 2: Chat / Q&A Interface
# ======================================================
if st.session_state.analysis_report:
    st.divider()
    st.subheader("💬 Ask Questions About Your Report")

    # Display existing conversation
    for user_q, ai_a in st.session_state.conversation:
        st.chat_message("user").markdown(f"**You:** {user_q}")
        st.chat_message("assistant").markdown(ai_a)

    # Chat input
    user_input = st.chat_input("Type a medical question about your report...")

    if user_input:
        st.chat_message("user").markdown(f"**You:** {user_input}")

        retrieved_context = st.session_state.knowledge_base.retrieve(user_input)
        with st.expander("🔍 Retrieved Context (RAG Evidence)"):
            st.markdown(retrieved_context if retrieved_context.strip() else "_No relevant context found._")

        with st.spinner("🤖 Reasoning..."):
            answer = generate_qna(
                st.session_state.analysis_report,
                st.session_state.conversation,
                user_input,
                retrieved_context
            )

        st.chat_message("assistant").markdown(answer)
        st.session_state.conversation.append((user_input, answer))

else:
    st.info("⬅️ Upload a medical image first, then click **🧠 Analyze Medical Image** to start.")

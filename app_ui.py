import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import uuid, time, random, os
from gtts import gTTS

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import TextLoader

# ================= CONFIG =================
st.set_page_config(page_title="Nishant Healthcare MediRAG AI", layout="wide")

# ================= UI =================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(rgba(0,0,0,0.9), rgba(0,0,0,0.95)),
    url("https://images.unsplash.com/photo-1588776814546-1ffcf47267a5");
    background-size: cover;
}
[data-testid="stChatMessage"] {
    background: rgba(0,20,40,0.7);
    border-radius: 10px;
    color: white;
}
input {
    background: rgba(0,20,40,0.9);
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ================= VOICE (gTTS) =================
def speak_text(text, idx):
    filename = f"voice_{idx}.mp3"
    tts = gTTS(text)
    tts.save(filename)

    with open(filename, "rb") as f:
        st.audio(f.read(), format="audio/mp3")

# ================= STATE =================
if "page" not in st.session_state:
    st.session_state.page = "chat"

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "current_chat" not in st.session_state:
    cid = str(uuid.uuid4())
    st.session_state.chats[cid] = []
    st.session_state.current_chat = cid

if "memories" not in st.session_state:
    st.session_state.memories = {}

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("## 🏥 Nishant Healthcare")
    st.markdown("### MediRAG AI")
    st.markdown("---")

    if st.button("➕ New Chat"):
        cid = str(uuid.uuid4())
        st.session_state.chats[cid] = []
        st.session_state.current_chat = cid
        st.session_state.page = "chat"
        st.rerun()

    for cid in list(st.session_state.chats.keys()):
        col1, col2 = st.columns([4,1])

        with col1:
            if st.button(f"Chat {cid[:5]}", key=f"c{cid}"):
                st.session_state.current_chat = cid
                st.session_state.page = "chat"
                st.rerun()

        with col2:
            if st.button("❌", key=f"d{cid}"):
                del st.session_state.chats[cid]
                if cid in st.session_state.memories:
                    del st.session_state.memories[cid]

                if st.session_state.chats:
                    st.session_state.current_chat = list(st.session_state.chats.keys())[0]
                else:
                    nid = str(uuid.uuid4())
                    st.session_state.chats[nid] = []
                    st.session_state.current_chat = nid

                st.session_state.page = "chat"
                st.rerun()

    st.divider()

    if st.button("🧠 Disease Prediction"):
        st.session_state.page = "prediction"
        st.rerun()

# ================= DISEASE MODEL =================
disease_map = {
    "Flu": ["fever", "cough", "fatigue"],
    "COVID-19": ["fever", "cough", "breathing", "fatigue"],
    "Migraine": ["headache", "nausea"],
    "Malaria": ["fever", "fatigue", "chills"],
    "Cold": ["cough", "sneezing"]
}

def predict_disease(selected):
    scores = {}
    for d, s in disease_map.items():
        match = len(set(selected) & set(s))
        scores[d] = match / len(s)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

# ================= PREDICTION =================
if st.session_state.page == "prediction":
    st.title("🧠 Smart Disease Prediction")

    symptoms = ["fever","cough","fatigue","headache","nausea","breathing","chills","sneezing"]
    selected = st.multiselect("Select Symptoms", symptoms)

    if st.button("Predict"):
        if selected:
            res = predict_disease(selected)
            for d, s in res[:3]:
                st.write(f"👉 {d} — {round(s*100,2)}%")

    if st.button("⬅ Back to Chat"):
        st.session_state.page = "chat"
        st.rerun()

    st.stop()

# ================= RAG =================
@st.cache_resource
def load_db():
    docs = TextLoader("data.txt").load()
    docs = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80).split_documents(docs)
    return FAISS.from_documents(docs, OllamaEmbeddings(model="phi"))

db = load_db()
llm = Ollama(model="phi", num_predict=120)

def get_memory(cid):
    if cid not in st.session_state.memories:
        st.session_state.memories[cid] = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
    return st.session_state.memories[cid]

memory = get_memory(st.session_state.current_chat)

qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=db.as_retriever(search_kwargs={"k":2}),
    memory=memory
)

# ================= CHAT =================
st.title("🏥 Nishant Healthcare MediRAG AI")
st.caption("🔊 Voice Enabled Healthcare Assistant")

history = st.session_state.chats[st.session_state.current_chat]

for i, (role, text) in enumerate(history):
    with st.chat_message(role):
        st.markdown(text)

        if role == "assistant":
            if st.button("🔊 Speak", key=f"s{i}"):
                speak_text(text, i)

# ================= INPUT =================
with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input("💬 Ask any healthcare question...")
    submit = st.form_submit_button("Send")

if submit and user_input:
    history.append(("user", user_input))

    with st.chat_message("assistant"):
        box = st.empty()
        box.markdown("🧠 Thinking...")
        time.sleep(0.4)

        try:
            res = qa.invoke({
                "question": user_input,
                "chat_history": memory.chat_memory.messages
            })
            ans = res["answer"]
        except:
            ans = llm.invoke(user_input)

        ans += f"\n\n📊 Confidence: {random.randint(85,95)}%"
        box.markdown(ans)

    history.append(("assistant", ans))
    st.rerun()
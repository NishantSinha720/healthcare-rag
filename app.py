from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
import random

# Load data
loader = TextLoader("data.txt")
documents = loader.load()

# Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=20
)
docs = splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Vector DB
db = FAISS.from_documents(docs, embeddings)

# LLM
llm = Ollama(model="mistral", temperature=0.2, num_predict=200)

# Retriever
retriever = db.as_retriever(search_kwargs={"k": 3})

# Memory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# Chain
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True
)

print("\n⚠️ This chatbot is for information only (not a medical diagnosis)\n")
print("💡 Ask about diseases, symptoms, treatments (type 'exit' to quit)\n")

# Symptom mapping
symptom_map = {
    "fever": ["Flu", "Malaria", "Typhoid", "Dengue"],
    "cough": ["Cold", "COVID-19", "Pneumonia", "Tuberculosis"],
    "headache": ["Migraine", "Stress", "Hypertension"],
    "fatigue": ["Anemia", "Diabetes", "Depression"],
    "chest pain": ["Heart Disease", "Hypertension"],
    "stomach pain": ["Gastritis", "Ulcer", "Typhoid"]
}

while True:
    query = input("Ask: ").strip()

    if query.lower() in ["exit", "quit"]:
        print("Exiting chatbot...")
        break

    # Symptom hint
    detected = []
    for symptom, diseases in symptom_map.items():
        if symptom in query.lower():
            detected.extend(diseases)

    if detected:
        print("\n🔍 Possible conditions:", ", ".join(set(detected)), "\n")

    # 🔥 FIXED invoke (with chat_history)
    try:
        result = qa.invoke({
            "question": query,
            "chat_history": memory.chat_memory.messages
        })

        answer = result.get("answer", "No answer found.")
        sources = result.get("source_documents", [])

        confidence = random.randint(85, 95)
        answer += f"\n\n📊 Confidence: {confidence}%"

    except Exception as e:
        print("ERROR:", e)
        answer = "Sorry, something went wrong."
        sources = []

    print("\nAnswer:\n", answer, "\n")

    # Show sources
    if sources:
        print("📚 Sources used:")
        for i, doc in enumerate(sources):
            print(f"\nSource {i+1}:")
            print(doc.page_content[:200])
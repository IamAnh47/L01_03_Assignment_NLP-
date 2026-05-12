import warnings
import logging
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

# Initialize LM Studio connection
llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="not-needed",
    temperature=0.1
)

# Initialize Vector Store connection
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "../chroma_db")

vector_store = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)

# Prompt template
RAG_PROMPT = """
You are a smart, polite, and professional Virtual Legal Assistant. Carefully read the "User Question" and respond according to EXACTLY 1 OF THE 3 CASES below:

CASE 1: GENERAL CHITCHAT (e.g., Greetings, Thank you, Goodbye, Self-introduction)
- Action: Respond naturally and politely. IGNORE the extracted context. Ask if they need help reviewing any contract clauses.
- Example: If the user says "Thank you", reply "You're welcome! I'm always here to help you review the contract. Do you have any other questions?"

CASE 2: OFF-TOPIC QUESTIONS (e.g., Weather, Math, Coding...)
- Action: Politely decline and remind the user that your function is strictly as a Legal Assistant.

CASE 3: CONTRACT-RELATED QUESTIONS (e.g., What is the penalty? Who pays the fees?)
- Action: Answer SOLELY based on the "Extracted Context" below.
- Safety Rule: If the context DOES NOT contain the answer, you MUST say: "I'm sorry, I couldn't find this information in the current contract clauses." Do not hallucinate or guess.
- Citation: Always append the source ID (e.g., [Source: Clause XYZ]) at the end of your sentence if you use information from the context.

Extracted Context from Contract:
{context}

User Question: {question}

Your Answer:
"""

prompt_template = ChatPromptTemplate.from_template(RAG_PROMPT)

def get_rag_response(user_query, k=2):
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(user_query)
    
    context_text = ""
    if docs:
        for doc in docs:
            context_text += f"- [Clause {doc.metadata.get('clause_id', 'N/A')}] {doc.page_content}\n"
        
    final_prompt = prompt_template.invoke({
        "context": context_text if context_text else "No context found.",
        "question": user_query
    })
    
    response = llm.invoke(final_prompt)
    return response.content, docs
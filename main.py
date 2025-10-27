"""from langchain_core.messages import HumanMessage
from rag.graph_flow import graph 

if __name__ == "__main__":
    user_question = "Is a Ruger Mini-14 Ranch Rifle with fixed stock and 5-round magazine legal in NYC?"

    # Initial state for LangGraph
    state = {
        "question": user_question,
        "docs": [],
        "context": "",
        "messages": [HumanMessage(content=user_question)]
    }

    # Run the graph
    final = graph.invoke(state)

    print("\n──────────────────────────────")
    print(" Final Answer:")
    print(final["messages"][-1].content)
    print("──────────────────────────────\n")
"""

# main.py
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from rag.graph_flow import graph
from rag.shared_state import AgentState

load_dotenv()

# Initialize FastAPI app
app = FastAPI()

# CORS (allow front-end to talk to back-end)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------- Models for request / response ---------
class Question(BaseModel):
    question: str

class Answer(BaseModel):
    answer: str


# --------- Core RAG Runner ---------
def run_graph_for_question(user_question: str) -> str:
    """Runs the LangGraph agent and ensures we always return a final answer string."""
    # Initial state
    state: AgentState = {
        "question": user_question,
        "docs": [],
        "context": "",
        "messages": [HumanMessage(content=user_question)],
    }

    # Run the graph once
    final_state = graph.invoke(state)
    last_msg = final_state["messages"][-1]

    # CASE 1 — simple AI answer (no tools)
    if isinstance(last_msg, AIMessage) and last_msg.content and not getattr(last_msg, "tool_calls", None):
        return last_msg.content

    # CASE 2 — model requested a tool, run the graph again to complete the loop
    if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
        final_state = graph.invoke(final_state)
        last_msg = final_state["messages"][-1]
        if isinstance(last_msg, AIMessage) and last_msg.content:
            return last_msg.content
        else:
            return str(getattr(last_msg, "content", last_msg))

    # CASE 3 — fallback stringify (safety net)
    return str(getattr(last_msg, "content", last_msg))


# --------- API Endpoint ---------
@app.post("/ask", response_model=Answer)
def ask(q: Question):
    """Frontend calls this endpoint with a firearm/legal question."""
    try:
        answer = run_graph_for_question(q.question)
        return {"answer": answer}
    except Exception as e:
        print(" Error during /ask:", e)
        return {"answer": f"Server error: {e}"}


# --------- Serve Frontend ---------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# Mount static files (CSS, JS)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Serve index.html
@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))



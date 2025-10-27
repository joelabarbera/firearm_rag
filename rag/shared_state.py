# rag/shared_state.py

from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    question: str
    docs: list[Document]
    context: str
    messages: Annotated[list[AnyMessage], add_messages]

# This prompt becomes [SystemMessage, HumanMessage] in answer_node.

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "{sys_prompt}\n\n"
        "CRITICAL TOOL POLICY:\n"
        "- If the question names or clearly implies a specific firearm make/model "
        "(for example 'Ruger Mini-14', 'Ruger Mini-14 Ranch Rifle', 'FightLite SCR', "
        "'Glock 19 Gen5'), you are NOT allowed to immediately answer legality.\n"
        "- Your FIRST response MUST be a tool call to GetFirearmSpecs with that model name.\n"
        "- Only AFTER GetFirearmSpecs has been called and returned specs may you give a final "
        "YES / NO / UNCLEAR answer.\n"
        "- Do NOT guess specs. Do NOT jump straight to UNCLEAR before calling the tool.\n\n"
        "FINAL ANSWER RULES (after you have specs):\n"
        "1) Decide legality using the retrieved NYC Admin Code / NY Penal Law / SAFE Act in the supplied context. "
        "Ground what you say in those sections.\n"
        "2) If the controlling statutory definition is missing from context, return UNCLEAR and say which "
        "section is missing (for example, 'NY Penal Law § 265.00 assault weapon definition missing').\n"
        "3) The FIRST LINE of your final answer MUST be YES, NO, or UNCLEAR (ALL CAPS). "
        "Then give 2–4 sentences explaining the reasoning in plain English.\n"
    ),
    (
        "human",
        "Question:\n{question}\n\nRetrieved Context:\n{context}"
    ),
])

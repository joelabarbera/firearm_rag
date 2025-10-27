import os
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.documents import Document
from prompts.system_prompt import sys_prompt
from rag.retriever import retrieve_node, re_retrieve_node, tool_node, answer_node, load_chroma_db
from langgraph.graph import START, StateGraph
from rag.shared_state import AgentState
from dotenv import load_dotenv


load_dotenv()

DB_PATH = "/Users/josephlabarbera/Desktop/Firearm_RAG_Docs/firearm_chroma_db"
vector_store = load_chroma_db(DB_PATH)

g = StateGraph(AgentState)

g.add_node("retrieve",     lambda s: retrieve_node(s, vector_store))
g.add_node("answer",       lambda s: answer_node(s, sys_prompt))
g.add_node("tools",        tool_node)
g.add_node("re_retrieve",  lambda s: re_retrieve_node(s, vector_store))

g.add_conditional_edges(
    "answer",
    tools_condition,
    {"tools": "tools", "__end__": "__end__"}
)

g.add_edge("retrieve", "answer")
g.add_edge("tools", "re_retrieve")  
g.add_edge("re_retrieve", "answer")
g.set_entry_point("retrieve")

graph = g.compile()
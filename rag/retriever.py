import os
from typing import List
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AnyMessage
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from pdf2image import convert_from_path
import pytesseract
from rag.shared_state import AgentState, prompt
from dotenv import load_dotenv
from prompts.system_prompt import sys_prompt




load_dotenv()

#ocr_folder = "/content/drive/My Drive/Firearm_RAG_Docs/OCR"
#Read pdf that need OCR for split/embed
def read_ocr_text(folder_name):
    if not os.path.exists(folder_name):
        raise FileNotFoundError(f"Folder not found: {folder_name}")

    pdf_files = [
        os.path.join(folder_name, f)
        for f in os.listdir(folder_name)
        if f.lower().endswith(".pdf")
    ]

    ocr_docs = []

    for path in pdf_files:
        print(f"Processing: {path}")
        images = convert_from_path(path, dpi=300)

        for i, img in enumerate(images, start=1):
            txt = pytesseract.image_to_string(img)
            if txt and txt.strip():
                clean = " ".join(txt.split())
                ocr_docs.append(
                    Document(
                        page_content=clean,
                        metadata={"source": path, "page": i}
                    )
                )

        print(f"Finished {path}")

    print("\nTotal OCR pages with text:", len(ocr_docs))

    for d in ocr_docs[:3]:
        print("\nSOURCE:", d.metadata["source"])
        print("PAGE:", d.metadata["page"])
        print("SNIPPET:", d.page_content[:300])

    return ocr_docs

# Load reg pdf docs for split/embed
#data = "/content/drive/My Drive/Firearm_RAG_Docs/NoOCR"
def load_docs(folder, ocr_docs=None):

    loader = DirectoryLoader(
        path=folder,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )

    docs = loader.load()
    print(f"Loaded {len(docs)} page-documents with text layers")

    if ocr_docs:
        docs.extend(ocr_docs)
        print(f"\nTotal combined documents: {len(docs)} (Text + OCR)")
        print(f"OCR-only pages: {len(ocr_docs)}")

    return docs

#Split documents
def split_docs(docs, chunk_size=1400, chunk_overlap=300):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )

    all_splits = text_splitter.split_documents(docs)

    print(f"Split {len(docs)} documents into {len(all_splits)} sub-documents.")
    return all_splits

#Build a new Chroma vector store from document splits.
def build_chroma_db(all_splits, db_path, collection_name="firearm_laws"):
    if os.path.exists(db_path):
        import shutil
        shutil.rmtree(db_path)
    os.makedirs(db_path, exist_ok=True)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = Chroma.from_documents(
        documents=all_splits,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=db_path,
    )

    print(" Chroma DB built successfully!")
    print(" Location:", db_path)
    print(" Chunks stored:", vector_store._collection.count())

    return vector_store

#Load an existing Chroma vector store from disk.
def load_chroma_db(db_path, collection_name="firearm_laws"):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=db_path,
        embedding_function=embeddings,
    )

    print(" Connected to existing Chroma DB")
    print("Location:", db_path)
    print(" Chunks stored:", vector_store._collection.count())

    return vector_store

# Node to pull docs from database
def retrieve_node(state: AgentState, vector_store):
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(state["question"])
    ctx = "\n\n".join(d.page_content for d in docs)
    return {"docs": docs, "context": ctx}

# Node to see if model should use tool or end
def decide_node(state: AgentState):
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tool"
    return "end"

#Runs spec tool and returns output
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

@tool("GetFirearmSpecs")
def get_firearm_specs(firearm_name: str) -> str:
    """
    Get basic feature info for a firearm model.
    Always returns a string so the server will not crash.

    Features we care about:
    - stock type (fixed / folding / telescoping)
    - pistol grip (yes / no)
    - barrel threaded or not
    - detachable vs fixed magazine
    - typical magazine capacity
    """
    print(f"[TOOL CALLED] 🔍 Searching specs for: {firearm_name}")
    query = (
        f"{firearm_name} stock type fixed or folding or telescoping, "
        f"pistol grip yes or no, threaded barrel yes or no, "
        f"detachable magazine or fixed magazine, typical magazine capacity, "
        f'technical specs'
    )

    try:
        search = DuckDuckGoSearchRun()
        raw = search.invoke(query)
    except Exception as e:
        return (
            f"[spec_lookup_failed] Could not fetch live specs for '{firearm_name}'. "
            f"Error: {e}. "
            "Ask the user directly: stock type, pistol grip, threaded barrel, "
            "magazine type, and capacity."
        )

    if not isinstance(raw, str) or not raw.strip():
        return (
            f"[no_specs_found] No spec text found for '{firearm_name}'. "
            "Ask the user: stock type, pistol grip, threaded barrel, "
            "magazine type, and capacity."
        )

    cleaned = raw.strip()
    if len(cleaned) > 1200:
        cleaned = cleaned[:1200] + " ...[truncated]"

    return (
        f"[live_specs:{firearm_name}]\n"
        f"{cleaned}\n\n"
        "Summarize only these attributes: stock type, pistol grip, "
        "threaded barrel, detachable vs fixed mag, and mag capacity."
    )


tools = [get_firearm_specs]
tool_node = ToolNode(tools)

#Load model, prompt, and retreiver
def firearm_answer(question, vector_store, sys_prompt):
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    prompt = ChatPromptTemplate.from_messages([
        ("system", sys_prompt),
        ("human", "Question:\n{question}\n\nRetrieved Context:\n{context}")
    ])

    tools = [get_firearm_specs]
    llm = ChatOpenAI(model="gpt-5-nano", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    ctx_docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in ctx_docs)
    """
    citations = []
    for d in ctx_docs:
        meta = d.metadata or {}
        citations.append({
            "source": meta.get("source") or meta.get("file_path") or "unknown_source",
            "page": meta.get("page"),
            "chunk_start": meta.get("start_index")
        })
    """
    msgs = prompt.format_messages(question=question, context=context)
    resp = llm.invoke(msgs).content

    #return {"answer": resp, "citations": citations}
    return {"answer": resp}

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

def answer_node(state: AgentState, sys_prompt=sys_prompt):
    """
    Behavior:
    - FIRST PASS:
        Build a proper convo: [System, Human(with question+retrieved context)]
        Ask the LLM (with tools bound). It may either answer OR request GetFirearmSpecs.
    - LATER PASSES (after ToolNode has added ToolMessage with specs):
        Just send the accumulated message history back to the LLM (still tool-bound).
        Now that it has the tool result, it should give a final answer (no tool_calls).
    """

    llm = ChatOpenAI(model="gpt-5-nano", temperature=0)
    llm_with_tools = llm.bind_tools([get_firearm_specs])

    messages_so_far = state.get("messages", [])

    if not messages_so_far or isinstance(messages_so_far[-1], HumanMessage):
        #  FIRST PASS 
        initial_msgs = [
            SystemMessage(content=sys_prompt),
            HumanMessage(
                content=(
                    f"User question:\n{state['question']}\n\n"
                    f"Retrieved context:\n{state.get('context','')}\n\n"
                    "Answer using ONLY law text above. "
                    "If you need exact firearm specs (barrel length, stock type, "
                    "magazine type, etc.), call the GetFirearmSpecs tool instead of guessing."
                )
            )
        ]

        ai_msg = llm_with_tools.invoke(initial_msgs)
        # Append that ai_msg to conversation
        new_messages = messages_so_far + initial_msgs[0:0] + [initial_msgs[-1]] + [ai_msg]

    else:
        ai_msg = llm_with_tools.invoke(messages_so_far)
        new_messages = messages_so_far + [ai_msg]

    return {
        "messages": new_messages
    }


# After tool output, re-run retrieval to refine context
def re_retrieve_node(state: AgentState, vector_store):
    retriever = vector_store.as_retriever(search_kwargs={"k": 8})
    q = f"{state['question']} {state['messages'][-1].content}"
    docs = retriever.invoke(q)
    ctx = "\n\n".join(d.page_content for d in docs)
    return {"docs": docs, "context": ctx}

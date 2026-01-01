from typing import TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from pgvector import Vector

from app.db import connect
from app.embedding import embed
from app.stub_model import StubChatModel

TOP_K = 3
SNIPPET_LENGTH = 80

model = StubChatModel()


class AgentState(TypedDict, total=False):
    question: str
    documents: list
    answer: str


def retrieve(state: AgentState):
    with connect(vector=True) as conn:
        rows = conn.execute(
            "SELECT id, content FROM documents ORDER BY embedding <=> %s LIMIT %s",
            (Vector(embed(state["question"])), TOP_K),
        ).fetchall()
    return {"documents": [{"id": row[0], "content": row[1]} for row in rows]}


def generate(state: AgentState):
    documents = state["documents"]
    if documents:
        snippets = "; ".join(f"#{item['id']} {item['content'][:SNIPPET_LENGTH]}" for item in documents)
        context = f"Retrieved {len(documents)} documents: {snippets}."
    else:
        context = "Retrieved 0 documents."
    prompt = f"Question: {state['question']}. {context}"
    reply = model.invoke([HumanMessage(content=prompt)])
    return {"answer": reply.content}


builder = StateGraph(AgentState)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
agent_graph = builder.compile()

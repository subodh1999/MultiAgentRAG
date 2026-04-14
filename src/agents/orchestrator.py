from typing import List, TypedDict, Annotated
from langgraph.graph import StateGraph, END
import operator

# --- Import our custom agents ---
from src.agents.summarizer_agent import SummarizerAgent
from src.agents.debate_agent import get_pro_agent, get_con_agent, get_consensus_agent

# --- 1. Define the State (No change) ---
class DebateState(TypedDict):
    query: str
    documents: List[dict]
    draft_brief: str
    debate_history: Annotated[List[str], operator.add]
    final_brief: str

# --- 2. Initialize Agents (No change) ---
summarizer = SummarizerAgent()
pro_agent = get_pro_agent()
con_agent = get_con_agent()
consensus_agent = get_consensus_agent()

# --- 3. Define Graph Nodes ---

def node_summarize(state: DebateState) -> dict:
    print("--- Orchestrator: Summarizing ---")
    draft = summarizer.summarize(state['query'], state['documents'])
    return {"draft_brief": draft}

def node_pro_debate(state: DebateState) -> dict:
    print("--- Orchestrator: Pro Agent Turn ---")
    # This agent doesn't need the original docs
    argument = pro_agent.run(state['draft_brief'], state['debate_history'])
    return {"debate_history": [f"PRO_AGENT: {argument}"]}

def node_con_debate(state: DebateState) -> dict:
    print("--- Orchestrator: Con Agent Turn ---")
    # This agent doesn't need the original docs
    argument = con_agent.run(state['draft_brief'], state['debate_history'])
    return {"debate_history": [f"CON_AGENT: {argument}"]}

def node_consensus(state: DebateState) -> dict:
    print("--- Orchestrator: Generating Consensus ---")
    # We now pass the original documents to the consensus agent
    final_brief = consensus_agent.run(
        state['draft_brief'], 
        state['debate_history'],
        state['documents']  # Pass the source documents
    )
    return {"final_brief": final_brief}

# --- 4. Build the Graph (No change) ---

def build_graph():
    """Builds the LangGraph state machine."""
    workflow = StateGraph(DebateState)

    workflow.add_node("summarize", node_summarize)
    workflow.add_node("pro_debate", node_pro_debate)
    workflow.add_node("con_debate", node_con_debate)
    workflow.add_node("consensus", node_consensus)

    workflow.set_entry_point("summarize")
    workflow.add_edge("summarize", "pro_debate")
    workflow.add_edge("pro_debate", "con_debate")
    workflow.add_edge("con_debate", "consensus")
    workflow.add_edge("consensus", END)

    app = workflow.compile()
    print("LangGraph debate orchestrator compiled successfully.")
    return app
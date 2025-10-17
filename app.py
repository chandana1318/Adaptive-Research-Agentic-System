import streamlit as st
import traceback
from langgraph.graph import StateGraph, END
from agents import (
    ResearchState,
    PlannerAgent,
    WebDiscoveryAgent,
    KnowledgeGraphBuilderAgent,
    HypothesisAgent,
    EvaluatorAgent,
    ReportSynthesizer
)
from config import kg, llm
from langchain.schema import HumanMessage

# ============================================================================
# LANGGRAPH WORKFLOW DEFINITION
# ============================================================================

def create_research_workflow():
    """Create the LangGraph workflow for the research assistant."""
    planner = PlannerAgent()
    web_discovery = WebDiscoveryAgent()
    kg_builder = KnowledgeGraphBuilderAgent()
    hypothesis = HypothesisAgent()
    evaluator = EvaluatorAgent()
    synthesizer = ReportSynthesizer()
    
    workflow = StateGraph(ResearchState)
    
    workflow.add_node("planner", planner.plan)
    workflow.add_node("web_discovery", web_discovery.discover)
    workflow.add_node("kg_builder", kg_builder.build)
    workflow.add_node("hypothesis", hypothesis.hypothesize)
    workflow.add_node("evaluator", evaluator.evaluate)
    workflow.add_node("synthesizer", synthesizer.synthesize)
    
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "web_discovery")
    workflow.add_edge("web_discovery", "kg_builder")
    workflow.add_edge("kg_builder", "hypothesis")
    workflow.add_edge("hypothesis", "evaluator")
    workflow.add_edge("evaluator", "synthesizer")
    workflow.add_edge("synthesizer", END)
    
    return workflow.compile()

# ============================================================================
# RESEARCH EXECUTION
# ============================================================================

def run_research(research_goal: str, max_iterations: int = 1):
    """Run the autonomous research assistant."""
    initial_state = ResearchState(
        research_goal=research_goal,
        research_plan=[],
        messages=[],
        current_step=0, search_queries=[], search_results=[], extracted_entities=[],
        extracted_relationships=[], hypotheses=[], validated_hypotheses=[],
        final_report="", feedback={}, iteration_count=0, max_iterations=max_iterations
    )
    
    app = create_research_workflow()
    
    try:
        final_state = app.invoke(initial_state)
        return final_state
    except Exception as e:
        st.error(f"Error during research: {e}")
        traceback.print_exc()
        return None

# ============================================================================
# STREAMLIT APP
# ============================================================================

st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("🤖 Autonomous AI Research Assistant")

# Sidebar for input
with st.sidebar:
    st.header("Research Configuration")
    research_goal = st.text_area(
        "Enter Research Goal",
        value="Find emerging trends in AI agents from the past 6 months",
        height=100
    )
    max_iterations = st.number_input("Max Iterations", min_value=1, value=1)
    start_button = st.button("Start Research")

# Main content
if start_button:
    with st.spinner("Running research... This may take a while."):
        final_state = run_research(research_goal, max_iterations)
    
    if final_state:
        st.session_state.final_state = final_state
        st.success("Research Complete!")
        with st.expander("View Final Report", expanded=True):
            st.markdown(final_state['final_report'])

# Chatbot section if research is done
if 'final_state' in st.session_state:
    st.header("💬 Research Chatbot - Ask questions about the findings")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about the research findings"):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Use the chatbot logic
                context = f"Research Goal: {st.session_state.final_state['research_goal']}\nFinal Report:\n{st.session_state.final_state['final_report']}"
                kg_info_list = kg.search_entities(prompt)
                kg_info = '\n'.join([f"• {r['name']} ({r['type']})" for r in kg_info_list]) if kg_info_list else 'No specific matches.'
                
                llm_prompt = f"""You are a research assistant. Answer the user's question based on the provided research context and knowledge graph info.
Research Context:
{context}
Knowledge Graph Info:
{kg_info}
User Question: {prompt}
Answer:"""
                
                response = llm.invoke([HumanMessage(content=llm_prompt)])
                answer = response.content
                st.markdown(answer)
        
        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": answer})

# Cleanup (note: in Streamlit, connections might need more careful handling in production)
# For simplicity, close on app end if possible, but Streamlit reruns don't allow easy teardown.
# Consider using a context manager or external management for Neo4j in production.

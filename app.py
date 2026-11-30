
import uuid
import streamlit as st

from langchain_core.messages import HumanMessage
from orchestration.workflow import finance_assistant

st.set_page_config(
    page_title="AI Finance Assistant",
    page_icon="📊",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# Sidebar
with st.sidebar:
    st.header("AI Finance Assistant")

    st.markdown("""
    ### Available capabilities
    - Financial Q&A
    - Portfolio analysis
    - Stock market analysis
    - Financial goal planning
    - Financial news
    """)

    st.divider()

    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    st.caption("Powered by LangGraph")

# Main interface
st.title("AI Finance Assistant")

st.caption(
    "Your multi-agent assistant for financial "
    "research and analysis."
)

# Render conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("agents"):
            with st.expander("Agent execution details"):
                st.write(message["agents"])

# Accept user input
question = st.chat_input(
    "Ask a financial question..."
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing your question..."):
            try:
                config = {
                    "configurable": {
                        "thread_id": (
                            st.session_state.thread_id
                        )
                    }
                }

                result = finance_assistant.invoke(
                    {
                        "question": question,
                        "messages": [
                            HumanMessage(content=question)
                        ]
                    },
                    config=config
                )

                answer = result["final_response"]
                agents = result.get(
                    "selected_agents", []
                )

                st.markdown(answer)

                with st.expander(
                    "Agent execution details"
                ):
                    st.write("Selected agents:", agents)
                    st.write(
                        "Resolved question:",
                        result.get("resolved_question")
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "agents": agents
                })

            except Exception:
                st.error(
                    "Unable to complete the analysis. "
                    "Please try again."
                )

st.divider()

st.caption(
    "For informational and educational purposes. "
    "Not personalized financial advice."
)
from typing import Literal
from langgraph.graph import MessagesState


AgentName = Literal[
    "finance_qa",
    "portfolio",
    "market",
    "goal",
    "news"
]


class FinanceState(MessagesState, total=False):
    question: str
    resolved_question: str
    conversation_summary: str
    selected_agents: list[AgentName]
    agent_responses: dict[str, str]
    final_response: str
    errors: list[str]
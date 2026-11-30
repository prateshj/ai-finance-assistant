from typing import Callable

from agents.finance_agent import run_finance_agent
from agents.goal_agent import run_goal_agent
from agents.market_agent import run_market_agent
from agents.news_agent import run_news_agent
from agents.portfolio_agent import run_portfolio_agent

from orchestration.state import AgentName


AGENT_REGISTRY: dict[AgentName, Callable[[str], str]] = {
    "finance_qa": run_finance_agent,
    "portfolio": run_portfolio_agent,
    "market": run_market_agent,
    "goal": run_goal_agent,
    "news": run_news_agent
}
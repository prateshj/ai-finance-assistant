
from langchain_core.tools import tool
from services.news_data import get_financial_news


@tool
def search_financial_news(
    query: str,
    max_articles: int = 10
) -> dict:
    """Search recent financial news about companies,
    stocks, sectors or economic developments.
    Returns headlines, publishers, dates and links
    from the last seven days.
    """

    articles = get_financial_news(
        query=query,
        max_articles=max_articles
    )

    return {
        "query": query,
        "article_count": len(articles),
        "news_window_days": 7,
        "source": "Google News RSS",
        "content_type": "headlines_only",
        "articles": articles
    }

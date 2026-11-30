
import requests
import xml.etree.ElementTree as ET


def get_financial_news(
    query: str,
    max_articles: int = 10
) -> list[dict]:
    """Retrieve recent financial news headlines."""

    query = query.strip()

    if not query:
        raise ValueError("News query cannot be empty.")

    if not 1 <= max_articles <= 30:
        raise ValueError(
            "max_articles must be between 1 and 30."
        )

    url = "https://news.google.com/rss/search"

    params = {
        "q": f"{query} when:7d",
        "hl": "en-IN",
        "gl": "IN",
        "ceid": "IN:en"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    articles = []
    seen_titles = set()

    for item in root.findall("./channel/item"):

        title = item.findtext("title", "").strip()

        if not title or title.lower() in seen_titles:
            continue

        seen_titles.add(title.lower())

        articles.append({
            "title": title,
            "source": item.findtext(
                "source", "Unknown"
            ),
            "published_at": item.findtext(
                "pubDate", ""
            ),
            "url": item.findtext("link", "")
        })

        if len(articles) >= max_articles:
            break

    return articles

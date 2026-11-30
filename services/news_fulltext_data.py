
from urllib.parse import urlparse

import trafilatura
from googlenewsdecoder import gnewsdecoder


def resolve_article_url(url: str) -> str:
    """Resolve Google News URLs to publisher URLs."""

    if urlparse(url).hostname == "news.google.com":

        result = gnewsdecoder(url)

        if result.get("success"):
            return result["decoded_url"]

        raise ValueError(
            "Google News URL resolution failed."
        )

    return url


def get_article_content(
    url: str,
    max_chars: int = 12000
) -> dict:
    """Retrieve and extract accessible article text."""

    publisher_url = None

    try:
        publisher_url = resolve_article_url(url)

        downloaded = trafilatura.fetch_url(
            publisher_url
        )

        if not downloaded:
            raise ValueError(
                "Unable to download article."
            )

        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            favor_precision=True
        )

        if not text or len(text.strip()) < 300:
            raise ValueError(
                "Insufficient article content."
            )

        return {
            "status": "success",
            "original_url": url,
            "publisher_url": publisher_url,
            "content_type": "article_text",
            "content": text[:max_chars],
            "original_characters": len(text),
            "truncated": len(text) > max_chars
        }

    except Exception as error:

        return {
            "status": "failed",
            "original_url": url,
            "publisher_url": publisher_url,
            "content_type": "unavailable",
            "content": None,
            "error": str(error)
        }

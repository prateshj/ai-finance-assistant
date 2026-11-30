
import yfinance as yf
import json


# from tools.market_tools import resolve_ticker

# print(resolve_ticker("Jio Platforms"))
# print(resolve_ticker("State Bank of India"))


for symbol in ["JPL.NS", "SBIN.NS"]:
    history = yf.Ticker(symbol).history(period="6mo")

    print(f"\nSymbol: {symbol}")
    print(f"Trading days: {len(history)}")
    print(history.tail())

# companies = [
#     "Jio Platforms",
#     "Reliance Industries",
#     "Jio Financial Services",
#     "State Bank of India",
#     "Tata Consultancy Services"
# ]

# for company in companies:

#     print(f"\n{'=' * 60}")
#     print(f"Searching: {company}")
#     print("=" * 60)

#     try:
#         search = yf.Search(
#             company,
#             max_results=5
#         )

#         for quote in search.quotes:

#             print(json.dumps({
#                 "symbol": quote.get("symbol"),
#                 "shortname": quote.get("shortname"),
#                 "longname": quote.get("longname"),
#                 "exchange": quote.get("exchange"),
#                 "quoteType": quote.get("quoteType")
#             }, indent=2))

#         if not search.quotes:
#             print("No results found.")

#     except Exception as error:
#         print(f"Search failed: {error!r}")

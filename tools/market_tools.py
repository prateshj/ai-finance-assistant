import math
from langchain_core.tools import tool
from services.market_data import get_historical_prices
import pandas as pd
import yfinance as yf


@tool
def analyze_stock(
    symbol: str,
    period: str = "6mo"
) -> dict:
    """Analyze historical stock or index performance.

    Supported periods: 1mo, 3mo, 6mo, 1y, 2y, 5y.
    Use Yahoo Finance symbols such as TCS.NS
    or ^NSEI for Nifty 50.
    """

    symbol = symbol.strip().upper()

    # history = get_historical_prices(symbol, period)

    try:
        history = get_historical_prices(symbol, period)

    except Exception:
        return {
            "status": "data_unavailable",
            "symbol": symbol,
            "period": period,
            "message": (
                f"Historical data is unavailable for {symbol}. "
                "Use resolve_ticker to verify the company "
                "name and ticker before retrying."
            ),
            "source": "Yahoo Finance"
        }

    prices = history["Close"]
    daily_returns = prices.pct_change().dropna()

    start_price = float(prices.iloc[0])
    end_price = float(prices.iloc[-1])

    # Historical return
    total_return = (
        end_price / start_price - 1
    ) * 100

    # Annualized volatility
    volatility = (
        float(daily_returns.std()) * math.sqrt(252) * 100
        if len(daily_returns) >= 2 else None
    )

    # Maximum drawdown
    running_max = prices.cummax()
    drawdown = prices / running_max - 1
    max_drawdown = abs(float(drawdown.min())) * 100

    # Moving averages
    ma_20 = (
        float(prices.tail(20).mean())
        if len(prices) >= 20 else None
    )

    ma_50 = (
        float(prices.tail(50).mean())
        if len(prices) >= 50 else None
    )

    # Simple trend classification
    if ma_20 is None or ma_50 is None:
        trend = "Insufficient data"
    elif end_price > ma_20 > ma_50:
        trend = "Bullish"
    elif end_price < ma_20 < ma_50:
        trend = "Bearish"
    else:
        trend = "Mixed"

    

    return {
        "symbol": symbol,
        "period": period,
        "start_date": str(history.index[0].date()),
        "end_date": str(history.index[-1].date()),
        "start_adjusted_price": round(start_price, 2),
        "end_adjusted_price": round(end_price, 2),
        "total_return_pct": round(total_return, 2),
        "annualized_volatility_pct":
            round(volatility, 2)
            if volatility is not None else None,
        "max_drawdown_pct": round(max_drawdown, 2),
        "ma_20": round(ma_20, 2)
            if ma_20 is not None else None,
        "ma_50": round(ma_50, 2)
            if ma_50 is not None else None,
        "trend": trend,
        "trading_days": len(prices),
        "source": "Yahoo Finance"
    }

def generate_comparison_insights(
    results: list[dict]
) -> dict:
    """Generate deterministic financial insights."""

    stocks = [
        row for row in results
        if not row["is_benchmark"]
    ]

    def rank(metric, descending=False):
        valid = [
            row for row in stocks
            if row[metric] is not None
        ]

        ranked = sorted(
            valid,
            key=lambda row: row[metric],
            reverse=descending
        )

        return [
            {
                "symbol": row["symbol"],
                "value": row[metric]
            }
            for row in ranked
        ]

    benchmark_performance = {}

    for stock in stocks:
        excess = stock[
            "excess_return_vs_benchmark_pp"
        ]

        if excess > 0:
            status = "outperformed"
        elif excess < 0:
            status = "underperformed"
        else:
            status = "matched_at_reported_precision"

        benchmark_performance[stock["symbol"]] = {
            "status": status,
            "excess_return_pp": excess
        }

    return {
        "return_ranking": rank(
            "total_return_pct",
            descending=True
        ),
        "volatility_ranking_low_to_high": rank(
            "annualized_volatility_pct"
        ),
        "drawdown_ranking_low_to_high": rank(
            "max_drawdown_pct"
        ),
        "sharpe_ranking_high_to_low": rank(
            "sharpe_ratio_zero_rf",
            descending=True
        ),
        "benchmark_performance": benchmark_performance
    }



def resolve_ticker(company_name: str) -> dict:
    """Search Yahoo Finance for listed securities.

    Return candidate ticker symbols and company names.
    Do not assume the first result is the correct match.
    """

    company_name = company_name.strip()

    if not company_name:
        return {
            "status": "invalid_input",
            "candidates": []
        }

    try:
        search = yf.Search(
            company_name,
            max_results=10
        )

        candidates = []

        for quote in search.quotes:
            if quote.get("quoteType") != "EQUITY":
                continue

            if not quote.get("symbol"):
                continue

            candidates.append({
                "symbol": quote.get("symbol"),
                "name": (
                    quote.get("longname")
                    or quote.get("shortname")
                ),
                "exchange": quote.get("exchange"),
                "type": quote.get("quoteType")
            })

        return {
            "status": (
                "candidates_found"
                if candidates else "not_found"
            ),
            "query": company_name,
            "candidates": candidates,
            "source": "Yahoo Finance"
        }

    except Exception:
        return {
            "status": "search_failed",
            "query": company_name,
            "candidates": [],
            "message": "Security search is unavailable."
        }


@tool

def compare_stocks(
    symbols: list[str],
    period: str = "6mo",
    benchmark: str = "^NSEI"
) -> dict:
    """Compare historical stock performance
    against a benchmark using common trading dates.

    Use verified Yahoo Finance ticker symbols.
    Resolve company names using resolve_ticker
    before calling this function.
    """

    symbols = list(dict.fromkeys(
        s.strip().upper() for s in symbols
        if s.strip()
    ))

    benchmark = benchmark.strip().upper()

    if len(symbols) < 2:
        raise ValueError(
            "Provide at least two distinct stock symbols."
        )

    if not benchmark:
        raise ValueError("Benchmark is required.")

    all_symbols = list(dict.fromkeys(
        symbols + [benchmark]
    ))

    # price_series = {}
    price_series = {}
    historical_coverage = {}

    # Retrieve and validate historical data
    for symbol in all_symbols:
        try:
            history = get_historical_prices(
                symbol, period
            )

            if history.empty or "Close" not in history:
                raise ValueError(
                    "Historical prices unavailable."
                )

            prices = history["Close"].dropna().copy()

            if prices.empty:
                raise ValueError(
                    "No usable closing prices."
                )

            prices.index = pd.to_datetime(
                prices.index.date
            )

            price_series[symbol] = prices

            historical_coverage[symbol] = {
                "start_date": str(prices.index.min().date()),
                "end_date": str(prices.index.max().date()),
                "trading_days": int(len(prices))
            }

        except Exception:
            return {
                "status": "data_unavailable",
                "symbol": symbol,
                "period": period,
                "message": (
                    f"Could not retrieve usable historical "
                    f"prices for {symbol}."
                ),
                "source": "Yahoo Finance"
            }

    # Align common trading dates
    aligned = pd.concat(
        price_series, axis=1, join="inner"
    ).dropna().sort_index()

    if len(aligned) < 3:
        raise ValueError(
            "Insufficient overlapping historical data."
        )

    if (aligned <= 0).any().any():
        raise ValueError("Invalid historical prices.")
    # Historical data coverage validation

    expected_trading_days = {
        "1mo": 21,
        "3mo": 63,
        "6mo": 126,
        "1y": 252,
        "2y": 504,
        "5y": 1260
    }

    expected_days = expected_trading_days[period]
    actual_days = len(aligned)

    coverage_ratio = min(
        actual_days / expected_days, 1.0
    )

    warnings = []

    coverage_status = (
        "complete"
        if coverage_ratio >= 0.80
        else "partial"
    )

    if coverage_status == "partial":
        warnings.append(
            f"Requested period: {period}. "
            f"Only {actual_days} common trading days "
            f"are available out of approximately "
            f"{expected_days} expected trading days. "
            "All metrics represent the available "
            "common period, not the full requested period."
        )

    if actual_days - 1 < 30:
        warnings.append(
            "Annualized volatility and Sharpe ratios "
            "are based on fewer than 30 return observations "
            "and may be statistically unreliable."
        )

    daily_returns = aligned.pct_change().dropna()

    benchmark_return = (
        aligned[benchmark].iloc[-1]
        / aligned[benchmark].iloc[0] - 1
    ) * 100

    results = []

    for symbol in all_symbols:

        prices = aligned[symbol]
        returns = daily_returns[symbol]

        # Total return
        total_return = (
            prices.iloc[-1] / prices.iloc[0] - 1
        ) * 100

        # Annualized volatility
        volatility = (
            returns.std() * math.sqrt(252) * 100
        )

        # Maximum drawdown
        drawdown = prices / prices.cummax() - 1
        max_drawdown = abs(drawdown.min()) * 100

        # Sharpe ratio assuming zero risk-free rate
        sharpe = (
            returns.mean() / returns.std()
            * math.sqrt(252)
            if returns.std() > 0 else None
        )

        results.append({
            "symbol": symbol,
            "is_benchmark": symbol == benchmark,
            "total_return_pct": round(
                float(total_return), 2
            ),
            "annualized_volatility_pct": round(
                float(volatility), 2
            ),
            "max_drawdown_pct": round(
                float(max_drawdown), 2
            ),
            "sharpe_ratio_zero_rf": (
                round(float(sharpe), 2)
                if sharpe is not None else None
            ),
            "excess_return_vs_benchmark_pp": round(
                float(total_return - benchmark_return), 2
            )
        })

    # return {
    #     "period": period,
    #     "benchmark": benchmark,
    #     "start_date": str(aligned.index[0].date()),
    #     "end_date": str(aligned.index[-1].date()),
    #     "common_trading_days": len(aligned),
    #     "comparison": results,
    #     "insights": generate_comparison_insights(results),
    #     "risk_free_rate_assumption": 0.0,
    #     "annualization_factor": 252,
    #     "source": "Yahoo Finance"
    # }

    return {
    "period": period,
    "requested_period": period,
    "benchmark": benchmark,

    "start_date": str(aligned.index[0].date()),
    "end_date": str(aligned.index[-1].date()),

    "common_trading_days": actual_days,
    "expected_trading_days": expected_days,

    "coverage_pct": round(
        coverage_ratio * 100, 2
    ),
    "coverage_status": coverage_status,
    "historical_coverage": historical_coverage,
    "warnings": warnings,

    "comparison": results,
    "insights": generate_comparison_insights(results),

    "risk_free_rate_assumption": 0.0,
    "annualization_factor": 252,
    "source": "Yahoo Finance"
}


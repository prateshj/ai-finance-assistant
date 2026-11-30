
import math
from typing import Any


SUPPORTED_METRICS = {
    "total_return_pct",
    "annualized_volatility_pct",
    "max_drawdown_pct",
    "sharpe_ratio_zero_rf",
    "excess_return_vs_benchmark_pp"
}


def validate_claims(
    claims: list[dict],
    tool_output: dict,
    tolerance: float = 0.005
) -> dict:
    """Validate structured numerical and comparison claims."""

    rows = {
        row["symbol"]: row
        for row in tool_output.get("comparison", [])
    }

    errors = []

    if not rows:
        return {
            "passed": False,
            "errors": ["Comparison data is missing."]
        }

    if not claims:
        return {
            "passed": False,
            "errors": ["No structured claims supplied."]
        }

    for index, claim in enumerate(claims):

        symbol = claim.get("symbol")
        metric = claim.get("metric")
        claim_type = claim.get("type")

        prefix = f"Claim {index + 1}"

        if symbol not in rows:
            errors.append(
                f"{prefix}: Unknown symbol {symbol}."
            )
            continue

        if metric not in SUPPORTED_METRICS:
            errors.append(
                f"{prefix}: Unsupported metric {metric}."
            )
            continue

        actual = rows[symbol].get(metric)

        if actual is None:
            errors.append(
                f"{prefix}: Metric unavailable."
            )
            continue

        if claim_type == "numeric":

            reported = claim.get("value")

            if (
                isinstance(reported, bool)
                or not isinstance(reported, (int, float))
                or not math.isfinite(reported)
            ):
                errors.append(
                    f"{prefix}: Invalid numerical value."
                )
                continue

            if not math.isclose(
                actual,
                reported,
                rel_tol=0,
                abs_tol=tolerance
            ):
                errors.append(
                    f"{prefix}: {symbol} {metric} "
                    f"reported as {reported}, "
                    f"expected {actual}."
                )

        elif claim_type == "comparison":

            other_symbol = claim.get("other_symbol")
            operator = claim.get("operator")

            if other_symbol not in rows:
                errors.append(
                    f"{prefix}: Unknown comparison symbol."
                )
                continue

            other_value = rows[other_symbol].get(metric)

            if other_value is None:
                errors.append(
                    f"{prefix}: Comparison metric unavailable."
                )
                continue

            operations = {
                ">": actual > other_value,
                "<": actual < other_value,
                "==": actual == other_value,
                ">=": actual >= other_value,
                "<=": actual <= other_value
            }

            if operator not in operations:
                errors.append(
                    f"{prefix}: Unsupported operator."
                )
                continue

            if not operations[operator]:
                errors.append(
                    f"{prefix}: Incorrect comparison. "
                    f"{symbol} ({actual}) {operator} "
                    f"{other_symbol} ({other_value})."
                )

        else:
            errors.append(
                f"{prefix}: Unsupported claim type."
            )

    return {
        "passed": len(errors) == 0,
        "claims_checked": len(claims),
        "errors": errors
    }


def format_value(
    value: Any,
    suffix: str = ""
) -> str:

    if value is None:
        return "N/A"

    return f"{value:.2f}{suffix}"


# def render_comparison_fallback(
#     tool_output: dict
# ) -> str:
#     """Generate a response directly from trusted tool data."""

#     rows = tool_output.get("comparison", [])

#     if not rows:
#         return "Comparison data is unavailable."

#     lines = [
#         "## Stock Performance Comparison",
#         "",
#         f"**Source:** {tool_output.get('source', 'Unknown')}",
#         (
#             f"**Period:** "
#             f"{tool_output.get('start_date', 'Unknown')} "
#             f"to {tool_output.get('end_date', 'Unknown')}"
#         ),
#         f"**Benchmark:** {tool_output.get('benchmark', 'Unknown')}",
#         "",
#         "| Symbol | Return | Volatility | Max Drawdown | Sharpe | Excess Return |",
#         "|---|---:|---:|---:|---:|---:|"
#     ]

#     for row in rows:

#         lines.append(
#             f"| {row['symbol']} "
#             f"| {format_value(row.get('total_return_pct'), '%')} "
#             f"| {format_value(row.get('annualized_volatility_pct'), '%')} "
#             f"| {format_value(row.get('max_drawdown_pct'), '%')} "
#             f"| {format_value(row.get('sharpe_ratio_zero_rf'))} "
#             f"| {format_value(row.get('excess_return_vs_benchmark_pp'), ' pp')} |"
#         )

#     lines.extend(["", "### Benchmark Performance", ""])

#     for row in rows:

#         if row.get("is_benchmark"):
#             continue

#         excess = row.get("excess_return_vs_benchmark_pp")
#         symbol = row["symbol"]

#         if excess is None:
#             continue

#         if excess > 0:
#             lines.append(
#                 f"- {symbol} outperformed the benchmark "
#                 f"by {excess:.2f} percentage points."
#             )

#         elif excess < 0:
#             lines.append(
#                 f"- {symbol} underperformed the benchmark "
#                 f"by {abs(excess):.2f} percentage points."
#             )

#         else:
#             lines.append(
#                 f"- {symbol} matched the benchmark "
#                 f"at the reported precision."
#             )

#     lines.extend([
#         "",
#         "Sharpe ratios assume a zero risk-free rate.",
#         "",
#         "Historical performance does not predict future returns.",
#         "",
#         "This response was generated directly from tool data."
#     ])

#     return "\n".join(lines)

def render_comparison_fallback(data: dict) -> str:
    """Render stock comparison directly from tool evidence."""

    lines = ["## Stock Performance Comparison", ""]

    # 1. Historical data coverage
    requested_period = data.get(
        "requested_period", data.get("period", "Unknown")
    )

    start_date = data.get("start_date", "Unknown")
    end_date = data.get("end_date", "Unknown")
    common_days = data.get("common_trading_days", "Unknown")
    coverage_pct = data.get("coverage_pct")
    coverage_status = data.get("coverage_status")

    lines.append(f"**Requested period:** {requested_period}")
    lines.append(
        f"**Actual analysis period:** {start_date} to {end_date}"
    )
    lines.append(f"**Common trading days:** {common_days}")
    lines.append(
        f"**Benchmark:** {data.get('benchmark', 'Unknown')}"
    )

    if coverage_pct is not None:
        lines.append(
            f"**Historical coverage:** {coverage_pct:.2f}%"
        )

    if coverage_status == "partial":
        lines.append(
            "**Note:** All metrics represent the available "
            "common period, not the full requested period."
        )

    lines.append("")

    # 2. Comparison table
    lines.append("### Performance Summary")
    lines.append("")

    rows = data.get("comparison", [])

    def fmt(value):
        return "N/A" if value is None else f"{value:.2f}"

    lines.append(
        "| Security | Return (%) | Volatility (%) | "
        "Drawdown (%) | Sharpe Ratio | Excess Return (pp) |"
    )

    lines.append(
        "|---|---:|---:|---:|---:|---:|"
    )

    for row in rows:
        symbol = row.get("symbol", "Unknown")

        if row.get("is_benchmark"):
            symbol += " (Benchmark)"

        lines.append(
            f"| {symbol} | "
            f"{fmt(row.get('total_return_pct'))} | "
            f"{fmt(row.get('annualized_volatility_pct'))} | "
            f"{fmt(row.get('max_drawdown_pct'))} | "
            f"{fmt(row.get('sharpe_ratio_zero_rf'))} | "
            f"{fmt(row.get('excess_return_vs_benchmark_pp'))} |"
        )

    # 3. Deterministic insights
    insights = data.get("insights", {})

    lines.append("")
    lines.append("### Key Insights")

    ranking_metrics = [
        ("return_ranking", "Highest historical return", "%"),
        ("volatility_ranking_low_to_high",
         "Lowest annualized volatility", "%"),
        ("drawdown_ranking_low_to_high",
         "Lowest maximum drawdown", "%"),
        ("sharpe_ranking_high_to_low",
         "Highest historical Sharpe ratio", "")
    ]

    for key, label, unit in ranking_metrics:
        ranking = insights.get(key, [])

        if ranking:
            first = ranking[0]

            lines.append(
                f"- **{label}:** "
                f"{first['symbol']} "
                f"({fmt(first['value'])}{unit})."
            )

    # 4. Benchmark performance
    benchmark_performance = insights.get(
        "benchmark_performance", {}
    )

    if benchmark_performance:
        lines.append("")
        lines.append("### Benchmark Performance")

        for symbol, result in benchmark_performance.items():

            status = result.get("status")
            excess = result.get("excess_return_pp")

            if excess is None:
                continue

            if status == "outperformed":
                lines.append(
                    f"- {symbol} outperformed the benchmark "
                    f"by {abs(excess):.2f} percentage points."
                )

            elif status == "underperformed":
                lines.append(
                    f"- {symbol} underperformed the benchmark "
                    f"by {abs(excess):.2f} percentage points."
                )

            else:
                lines.append(
                    f"- {symbol} matched the benchmark "
                    "at reported precision."
                )

    # 5. Historical data limitations
    warnings = data.get("warnings", [])

    if warnings:
        lines.append("")
        lines.append("### Data Limitations")

        for warning in warnings:
            lines.append(f"- **Warning:** {warning}")

    # 6. Methodology and source
    lines.append("")
    lines.append("### Methodology")

    risk_free_rate = data.get("risk_free_rate_assumption")
    annualization = data.get("annualization_factor")

    if risk_free_rate is not None:
        lines.append(
            f"- Risk-free rate assumption: {risk_free_rate:.2%}."
        )

    if annualization is not None:
        lines.append(
            f"- Annualization factor: {annualization} trading days."
        )

    lines.append(
        "- Historical performance does not predict future returns."
    )

    lines.append(
        f"- Data source: {data.get('source', 'Unknown')}."
    )

    return "\n".join(lines)

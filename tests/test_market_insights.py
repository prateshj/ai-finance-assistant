import pytest

from tools.market_tools import generate_comparison_insights


@pytest.fixture
def sample_results():
    return [
        {
            "symbol": "TCS.NS",
            "is_benchmark": False,
            "total_return_pct": 11.79,
            "annualized_volatility_pct": 34.53,
            "max_drawdown_pct": 18.98,
            "sharpe_ratio_zero_rf": 0.83,
            "excess_return_vs_benchmark_pp": 3.82
        },
        {
            "symbol": "INFY.NS",
            "is_benchmark": False,
            "total_return_pct": 1.13,
            "annualized_volatility_pct": 34.24,
            "max_drawdown_pct": 20.79,
            "sharpe_ratio_zero_rf": 0.24,
            "excess_return_vs_benchmark_pp": -6.84
        },
        {
            "symbol": "^NSEI",
            "is_benchmark": True,
            "total_return_pct": 7.97,
            "annualized_volatility_pct": 13.06,
            "max_drawdown_pct": 10.26,
            "sharpe_ratio_zero_rf": 1.26,
            "excess_return_vs_benchmark_pp": 0.0
        }
    ]


def test_metric_rankings(sample_results):
    insights = generate_comparison_insights(
        sample_results
    )

    expected = {
        "return_ranking": ["TCS.NS", "INFY.NS"],
        "volatility_ranking_low_to_high": [
            "INFY.NS", "TCS.NS"
        ],
        "drawdown_ranking_low_to_high": [
            "TCS.NS", "INFY.NS"
        ],
        "sharpe_ranking_high_to_low": [
            "TCS.NS", "INFY.NS"
        ]
    }

    for key, symbols in expected.items():
        actual = [
            row["symbol"] for row in insights[key]
        ]
        assert actual == symbols


def test_benchmark_performance(sample_results):
    insights = generate_comparison_insights(
        sample_results
    )

    performance = insights["benchmark_performance"]

    assert performance["TCS.NS"]["status"] == "outperformed"
    assert performance["INFY.NS"]["status"] == "underperformed"
    assert "^NSEI" not in performance

    # Test equal performance
    sample_results[0]["excess_return_vs_benchmark_pp"] = 0.0

    insights = generate_comparison_insights(
        sample_results
    )

    assert (
        insights["benchmark_performance"]["TCS.NS"]["status"]
        == "matched_at_reported_precision"
    )


def test_missing_sharpe_ratio(sample_results):
    sample_results[0]["sharpe_ratio_zero_rf"] = None

    insights = generate_comparison_insights(
        sample_results
    )

    assert insights["sharpe_ranking_high_to_low"] == [
        {"symbol": "INFY.NS", "value": 0.24}
    ]
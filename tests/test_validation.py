
import pytest
from unittest.mock import patch, MagicMock

from validation.deterministic import (
    validate_claims,
    render_comparison_fallback
)

from validation.llm_judge import (
    evaluate_response,
    JudgeResult
)


@pytest.fixture
def tool_output():
    return {
        "period": "6mo",
        "benchmark": "^NSEI",
        "start_date": "2026-05-26",
        "end_date": "2026-11-25",
        "source": "Yahoo Finance",
        "comparison": [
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
    }


def test_correct_numerical_claim(tool_output):

    claims = [{
        "type": "numeric",
        "symbol": "TCS.NS",
        "metric": "total_return_pct",
        "value": 11.79
    }]

    result = validate_claims(claims, tool_output)

    assert result["passed"] is True
    assert result["claims_checked"] == 1


def test_incorrect_numerical_claim(tool_output):

    claims = [{
        "type": "numeric",
        "symbol": "TCS.NS",
        "metric": "total_return_pct",
        "value": 15.79
    }]

    result = validate_claims(claims, tool_output)

    assert result["passed"] is False
    assert len(result["errors"]) == 1


def test_correct_comparison(tool_output):

    claims = [{
        "type": "comparison",
        "symbol": "TCS.NS",
        "metric": "total_return_pct",
        "operator": ">",
        "other_symbol": "INFY.NS"
    }]

    result = validate_claims(claims, tool_output)

    assert result["passed"] is True


def test_incorrect_volatility_comparison(tool_output):

    claims = [{
        "type": "comparison",
        "symbol": "TCS.NS",
        "metric": "annualized_volatility_pct",
        "operator": "<",
        "other_symbol": "INFY.NS"
    }]

    result = validate_claims(claims, tool_output)

    assert result["passed"] is False


def test_incorrect_benchmark_claim(tool_output):

    claims = [{
        "type": "comparison",
        "symbol": "INFY.NS",
        "metric": "total_return_pct",
        "operator": ">",
        "other_symbol": "^NSEI"
    }]

    result = validate_claims(claims, tool_output)

    assert result["passed"] is False


def test_empty_claims(tool_output):

    result = validate_claims([], tool_output)

    assert result["passed"] is False


def test_missing_metric(tool_output):

    tool_output["comparison"][0][
        "sharpe_ratio_zero_rf"
    ] = None

    claims = [{
        "type": "numeric",
        "symbol": "TCS.NS",
        "metric": "sharpe_ratio_zero_rf",
        "value": 0.83
    }]

    result = validate_claims(claims, tool_output)

    assert result["passed"] is False


def test_fallback_response(tool_output):

    response = render_comparison_fallback(
        tool_output
    )

    assert "11.79%" in response
    assert "Yahoo Finance" in response

    assert (
        "TCS.NS outperformed the benchmark"
        in response
    )

    assert (
        "INFY.NS underperformed the benchmark"
        in response
    )


@patch("validation.llm_judge.ChatOpenAI")
def test_llm_judge_pass(mock_model, tool_output):

    mock_judge = MagicMock()

    mock_model.return_value.with_structured_output.return_value = (
        mock_judge
    )

    mock_judge.invoke.return_value = JudgeResult(
        passed=True,
        numerical_accuracy=5,
        groundedness=5,
        financial_interpretation=5,
        completeness=5,
        issues=[],
        summary="All claims are supported."
    )

    result = evaluate_response(
        question="Compare TCS and Infosys.",
        response="TCS returned 11.79%.",
        tool_outputs=tool_output
    )

    assert result["passed"] is True
    assert result["overall_score"] == 100
    assert result["status"] == "completed"


@patch("validation.llm_judge.ChatOpenAI")
def test_llm_judge_reject(mock_model, tool_output):

    mock_judge = MagicMock()

    mock_model.return_value.with_structured_output.return_value = (
        mock_judge
    )

    mock_judge.invoke.return_value = JudgeResult(
        passed=True,
        numerical_accuracy=2,
        groundedness=5,
        financial_interpretation=5,
        completeness=5,
        issues=[],
        summary="Incorrect numerical claim."
    )

    result = evaluate_response(
        question="Compare TCS and Infosys.",
        response="TCS returned 50%.",
        tool_outputs=tool_output
    )

    assert result["passed"] is False


@patch("validation.llm_judge.ChatOpenAI")
def test_llm_judge_failure(mock_model, tool_output):

    mock_model.side_effect = TimeoutError(
        "Model unavailable"
    )

    result = evaluate_response(
        question="Compare TCS and Infosys.",
        response="TCS returned 11.79%.",
        tool_outputs=tool_output
    )

    assert result["passed"] is False
    assert result["status"] == "evaluation_failed"

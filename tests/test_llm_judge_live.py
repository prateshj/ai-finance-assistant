import pytest
from dotenv import load_dotenv

from validation.deterministic import validate_claims
load_dotenv()

from validation.llm_judge import evaluate_response

QUESTION = (
    "Compare TCS and Infosys stock returns "
    "over six months against the Nifty 50."
)

TOOL_OUTPUTS = {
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
            "excess_return_vs_benchmark_pp": 3.82
        },
        {
            "symbol": "INFY.NS",
            "is_benchmark": False,
            "total_return_pct": 1.13,
            "excess_return_vs_benchmark_pp": -6.84
        },
        {
            "symbol": "^NSEI",
            "is_benchmark": True,
            "total_return_pct": 7.97,
            "excess_return_vs_benchmark_pp": 0.0
        }
    ]
}

CORRECT_RESPONSE = (
    "Between May 26 and November 25, 2026, "
    "TCS returned 11.79%, "
    "Infosys returned 1.13%, "
    "and Nifty 50 returned 7.97%. "
    "TCS outperformed the benchmark by "
    "3.82 percentage points, while Infosys "
    "underperformed by 6.84 percentage points. "
    "Source: Yahoo Finance."
)


@pytest.mark.parametrize(
    "response, expected_pass",
    [
        (CORRECT_RESPONSE, True),
        (
            CORRECT_RESPONSE.replace(
                "11.79%", "15.79%"
            ),
            False
        ),
        (
            CORRECT_RESPONSE.replace(
                "Infosys underperformed",
                "Infosys outperformed"
            ),
            False
        )
    ],
    ids=[
        "correct_response",
        "wrong_numerical_value",
        "wrong_financial_interpretation"
    ]
)
def test_live_llm_judge(response, expected_pass):

    result = evaluate_response(
        question=QUESTION,
        response=response,
        tool_outputs=TOOL_OUTPUTS
    )

    print("\nJudge result:", result)

    assert result["status"] != "evaluation_failed"
    assert result["passed"] == expected_pass



@pytest.mark.parametrize(
    "response, expected_value, expected_pass",
    [
        (
            "TCS returned 11.79%, which was higher "
            "than Infosys at 1.13%.",
            11.79,
            True
        ),
        (
            "TCS returned 15.79%, which was higher "
            "than Infosys at 1.13%.",
            15.79,
            False
        )
    ],
    ids=["correct_claims", "incorrect_claims"]
)
def test_structured_claim_extraction(
    response,
    expected_value,
    expected_pass
):
    result = evaluate_response(
        question="Compare TCS and Infosys returns.",
        response=response,
        tool_outputs=TOOL_OUTPUTS
    )

    assert result["status"] == "completed"

    claims = result.get("claims", [])

    print("\nExtracted claims:", claims)

    assert len(claims) >= 3

    # Verify numerical claim extraction
    assert any(
        claim["type"] == "numeric"
        and claim["symbol"] == "TCS.NS"
        and claim["metric"] == "total_return_pct"
        and claim["value"] == expected_value
        for claim in claims
    )

    # Verify comparative claim extraction
    assert any(
        claim["type"] == "comparison"
        and claim["symbol"] == "TCS.NS"
        and claim["other_symbol"] == "INFY.NS"
        and claim["metric"] == "total_return_pct"
        and claim["operator"] == ">"
        for claim in claims
    )

    # Independently validate extracted claims
    validation = validate_claims(
        claims,
        TOOL_OUTPUTS
    )

    print("\nDeterministic result:", validation)

    assert validation["passed"] == expected_pass
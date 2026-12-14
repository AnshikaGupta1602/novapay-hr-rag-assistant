"""Entry point for testing all five assessment questions and interactive queries."""

import json
import sys

from rag import answer

ASSESSMENT_QUESTIONS = [
    (
        "Q1",
        "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    ),
    (
        "Q2",
        "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    ),
    (
        "Q3",
        "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    ),
    (
        "Q4",
        "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    ),
    (
        "Q5",
        "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
    ),
]


def run_assessment() -> None:
    """Run all five assessment questions and print their outputs."""
    print("=" * 72)
    print("NovaPay Global HR, Compensation & Benefits Policy Assistant")
    print("=" * 72)
    for label, question in ASSESSMENT_QUESTIONS:
        result = answer(question)
        print(f"\n{label}. {question}")
        print(f"Answer : {result['answer']}")
        print(f"Sources: {result['sources']}")
        print("-" * 72)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(json.dumps(answer(query), indent=2))
    else:
        run_assessment()

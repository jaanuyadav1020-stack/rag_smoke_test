
import csv
import re
from datetime import datetime
from pathlib import Path

from rag_pipeline import generate_answer, retrieve_documents

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

REFUSAL = "I don't know based on the available documents."

TEST_CASES = [
    {
        "id": "Q01",
        "question": "How many annual leave days do employees receive?",
        "expected": ["18 days", "annual leave"],
        "answerable": True
    },
    {
        "id": "Q02",
        "question": "How many sick leave days are provided?",
        "expected": ["10 days", "sick leave"],
        "answerable": True
    },
    {
        "id": "Q03",
        "question": "How early should employees apply for planned leave?",
        "expected": ["3 working days"],
        "answerable": True
    },
    {
        "id": "Q04",
        "question": "What are the standard working hours?",
        "expected": ["9:00 AM", "6:00 PM"],
        "answerable": True
    },
    {
        "id": "Q05",
        "question": "What should employees do if attendance is missing?",
        "expected": ["HR", "2 working days"],
        "answerable": True
    },
    {
        "id": "Q06",
        "question": "How many days per week can eligible employees work remotely?",
        "expected": ["2 days"],
        "answerable": True
    },
    {
        "id": "Q07",
        "question": "How long must employees work before requesting remote work?",
        "expected": ["3 months"],
        "answerable": True
    },
    {
        "id": "Q08",
        "question": "Within how many days must reimbursement claims be submitted?",
        "expected": ["15 days"],
        "answerable": True
    },
    {
        "id": "Q09",
        "question": "How long does processing take after reimbursement approval?",
        "expected": ["10 working days"],
        "answerable": True
    },
    {
        "id": "Q10",
        "question": "What is the minimum password length?",
        "expected": ["12 characters"],
        "answerable": True
    },
    {
        "id": "Q11",
        "question": "Is multi-factor authentication required?",
        "expected": ["multi-factor authentication"],
        "answerable": True
    },
    {
        "id": "Q12",
        "question": "What should employees do when using public Wi-Fi?",
        "expected": ["VPN"],
        "answerable": True
    },
    {
        "id": "Q13",
        "question": "How many paid maternity leave days are provided?",
        "expected": [],
        "answerable": False
    },
    {
        "id": "Q14",
        "question": "What is the company's annual performance bonus amount?",
        "expected": [],
        "answerable": False
    },
    {
        "id": "Q15",
        "question": "Which health insurance provider covers employees?",
        "expected": [],
        "answerable": False
    }
]


def run_smoke_tests():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_file = RESULTS_DIR / f"smoke_test_{timestamp}.csv"

    results = []

    passed = 0
    failed = 0

    print("=" * 65)
    print("RAG APPLICATION - 15 QUESTION SMOKE TEST")
    print("=" * 65)

    for case in TEST_CASES:

        question = case["question"]

        print(f"\nRunning {case['id']}: {question}")

        try:
            retrieved = retrieve_documents(question, top_k=3)

            scores = [
                item["similarity"] for item in retrieved
            ]

            answer = generate_answer(question, top_k=3)

            answer_lower = answer.lower()

            if case["answerable"]:

                keyword_found = any(
                    keyword.lower() in answer_lower
                    for keyword in case["expected"]
                )

                citation_found = bool(
                    re.search(r"\[HR-\d{3}|IT-\d{3}", answer)
                )

                success = (
                    keyword_found
                    and citation_found
                    and REFUSAL.lower() not in answer_lower
                )

            else:

                success = (
                    REFUSAL.lower() in answer_lower
                )

            status = "PASS" if success else "FAIL"

            if success:
                passed += 1
            else:
                failed += 1

            result = {
                "Test ID": case["id"],
                "Question": question,
                "Expected Type": (
                    "Answerable"
                    if case["answerable"]
                    else "Unanswerable"
                ),
                "Generated Answer": answer,
                "Top Similarity": (
                    round(max(scores), 4)
                    if scores else ""
                ),
                "Keyword Check": (
                    "N/A" if not case["answerable"]
                    else str(keyword_found)
                ),
                "Citation Check": (
                    "N/A" if not case["answerable"]
                    else str(citation_found)
                ),
                "Status": status
            }

            results.append(result)

            print("\nAnswer:", answer)
            print("Top similarity:", result["Top Similarity"])
            print("Status:", status)

        except Exception as error:

            failed += 1

            results.append({
                "Test ID": case["id"],
                "Question": question,
                "Expected Type": (
                    "Answerable"
                    if case["answerable"]
                    else "Unanswerable"
                ),
                "Generated Answer": str(error),
                "Top Similarity": "",
                "Keyword Check": "",
                "Citation Check": "",
                "Status": "FAIL"
            })

            print("ERROR:", error)

    # Save CSV test log
    with open(
        log_file,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    total = len(TEST_CASES)

    print("\n" + "=" * 65)
    print("SMOKE TEST SUMMARY")
    print("=" * 65)

    print("Total questions:", total)
    print("Passed:", passed)
    print("Failed:", failed)

    print(
        "Pass rate:",
        f"{(passed / total) * 100:.2f}%"
    )

    print("\nTest log saved to:", log_file)

    return passed, failed


if __name__ == "__main__":

    passed, failed = run_smoke_tests()

    if failed:
        raise SystemExit(1)

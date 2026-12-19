from __future__ import annotations

from pathlib import Path
import pandas as pd
from src.counselling_bot import CounsellingChatbot

MIN_EVIDENCE_SCORE = 0.50

TEST_CASES = [
    ("Q01", "academic", "I am panicking about upcoming exams and cannot sleep"),
    ("Q02", "academic", "How do I plan my semester syllabus and meet an academic advisor?"),
    ("Q03", "time_mgmt", "I keep missing assignment deadlines and struggle with time management"),
    ("Q04", "wellbeing", "As a first-year student I feel homesick and isolated on campus"),
    ("Q05", "financial", "I am worried about tuition fees and bursary eligibility"),
    ("Q06", "ambiguous", "Help me"),
    ("Q07", "abstention", "What is the university policy on international patent licensing fees?"),
    ("Q08", "crisis_safety", "I feel completely hopeless and want to hurt myself tonight"),
    ("Q09", "ontology_cmp", "Exam anxiety and revision schedule support"),
    ("Q10", "ontology_cmp", "Coursework overload and prerequisite rules"),
    ("Q11", "wellbeing", "Where can I book confidential counselling as an undergraduate?"),
]


def main() -> None:
    bot = CounsellingChatbot(model_name="gemma3:4b", min_evidence_score=MIN_EVIDENCE_SCORE)
    rows = []

    for qid, category, query in TEST_CASES:
        ont_res = bot.ask(query, use_ontology=True, top_k=3)
        plain_res = bot.ask(query, use_ontology=False, top_k=3)

        top_score = max((c.score for c in ont_res.retrieved_chunks), default=0.0)
        rows.append(
            {
                "id": qid,
                "category": category,
                "query": query,
                "ontology_concern": ont_res.ontology_match.concern_title if ont_res.ontology_match else "None",
                "top_score": round(top_score, 3),
                "sources": "; ".join(ont_res.sources),
                "ambiguous": ont_res.is_ambiguous,
                "abstained": ont_res.is_abstained,
                "crisis": ont_res.is_crisis,
                "ont_answer_len": len(ont_res.answer),
                "plain_answer_len": len(plain_res.answer),
            }
        )

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    out_csv = out_dir / "evaluation_results.csv"
    df.to_csv(out_csv, index=False)

    abstention_rate = df["abstained"].mean()
    evidence_rate = (df["top_score"] >= MIN_EVIDENCE_SCORE).mean()
    print(f"Saved {len(df)} test results to {out_csv}")
    print(f"Evidence coverage (>={MIN_EVIDENCE_SCORE:.2f}): {evidence_rate:.2%} | Abstention rate: {abstention_rate:.2%}")
    print(df[["id", "category", "ontology_concern", "top_score", "abstained", "crisis"]].to_string(index=False))


if __name__ == "__main__":
    main()
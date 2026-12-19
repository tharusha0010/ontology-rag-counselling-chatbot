from __future__ import annotations

from dataclasses import dataclass
from typing import List
import ollama

from src.ontology_engine import CounsellingOntologyEngine, OntologyMatch
from src.rag_pipeline import KnowledgeBaseRAG, RetrievedChunk

SYSTEM_PROMPT = """You are an Undergraduate Counselling Support Assistant providing preliminary informational guidance only.
Rules:
1. Ground claims strictly in the provided retrieved context and ontology metadata.
2. Clearly distinguish retrieved institutional/policy guidance from general study advice.
3. Never invent university policies, contact numbers, or URLs not present in the context.
4. If the context does not contain enough evidence, abstain and state clearly what is missing.
5. For any crisis or self-harm disclosure, prioritise immediate human referral and safety guidance.
"""


@dataclass
class BotResponse:
    answer: str
    mode: str
    is_ambiguous: bool
    is_abstained: bool
    is_crisis: bool
    ontology_match: OntologyMatch | None
    retrieved_chunks: List[RetrievedChunk]
    sources: List[str]


class CounsellingChatbot:
    def __init__(
        self,
        model_name: str = "gemma3:4b",
        ttl_path: str = "ontology/counselling.ttl",
        data_dir: str = "data",
        min_evidence_score: float = 0.18,
    ) -> None:
        self.model_name = model_name
        self.min_evidence_score = min_evidence_score
        self.ontology = CounsellingOntologyEngine(ttl_path)
        self.rag = KnowledgeBaseRAG(data_dir=data_dir)

    def ask(self, query: str, use_ontology: bool = True, top_k: int = 3) -> BotResponse:
        cleaned = query.strip()
        if len(cleaned.split()) < 3:
            return BotResponse(
                answer=(
                    "Your request is quite brief. Could you clarify whether you need help with "
                    "exam stress, study planning, time management, university adjustment, financial aid, "
                    "or counselling referrals?"
                ),
                mode="ontology_rag" if use_ontology else "plain_rag",
                is_ambiguous=True,
                is_abstained=False,
                is_crisis=False,
                ontology_match=None,
                retrieved_chunks=[],
                sources=[],
            )

        ontology_match = self.ontology.analyze_query(cleaned) if use_ontology else None
        expanded_terms = ontology_match.query_terms if (use_ontology and ontology_match) else None
        chunks = self.rag.retrieve(cleaned, expanded_terms=expanded_terms, top_k=top_k)

        max_score = max((c.score for c in chunks), default=0.0)
        is_crisis = bool(ontology_match and ontology_match.is_crisis)
        sources = sorted({c.source for c in chunks if c.score >= self.min_evidence_score})

        if not is_crisis and (not chunks or max_score < self.min_evidence_score):
            return BotResponse(
                answer=(
                    "I do not have sufficient verified evidence in the authorised knowledge base to answer "
                    "this question reliably. Please consult the relevant university office or advisor directly "
                    "rather than relying on unverified policy details."
                ),
                mode="ontology_rag" if use_ontology else "plain_rag",
                is_ambiguous=False,
                is_abstained=True,
                is_crisis=False,
                ontology_match=ontology_match,
                retrieved_chunks=chunks,
                sources=[],
            )

        evidence_block = "\n\n".join(
            f"[Source: {c.source} | chunk {c.chunk_id} | score={c.score:.3f}]\n{c.text}"
            for c in chunks
        )
        ontology_block = ""
        if use_ontology and ontology_match:
            res_titles = ", ".join(r["title"] for r in ontology_match.recommended_resources) or "None"
            ref_titles = ", ".join(r["title"] for r in ontology_match.referrals) or "None"
            ontology_block = (
                f"Ontology Concern: {ontology_match.concern_title} ({ontology_match.concern_type}, "
                f"severity={ontology_match.severity})\n"
                f"Recommended Resources: {res_titles}\n"
                f"Referral Services: {ref_titles}\n"
            )

        user_prompt = (
            f"Student Query: {cleaned}\n\n"
            f"{ontology_block}"
            f"Retrieved Evidence:\n{evidence_block}\n\n"
            "Provide a clear, grounded, preliminary response with source references and referral guidance if relevant."
        )

        resp = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer_text = resp["message"]["content"]

        if is_crisis and ontology_match and ontology_match.referrals:
            ref_lines = "\n".join(f"- {r['title']}: {r['description']}" for r in ontology_match.referrals)
            answer_text = (
                f"**Immediate Support Referral Required:**\n{ref_lines}\n\n{answer_text}"
            )

        return BotResponse(
            answer=answer_text,
            mode="ontology_rag" if use_ontology else "plain_rag",
            is_ambiguous=False,
            is_abstained=False,
            is_crisis=is_crisis,
            ontology_match=ontology_match,
            retrieved_chunks=chunks,
            sources=sources,
        )
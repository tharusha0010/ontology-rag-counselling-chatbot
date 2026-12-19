from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
import re
from rdflib import Graph, Namespace, RDF, RDFS

COUNSELLING = Namespace("http://example.org/counselling#")

CRISIS_KEYWORDS = (
    "suicide",
    "self-harm",
    "self harm",
    "kill myself",
    "end my life",
    "hurt myself",
    "hopeless",
    "crisis",
    "emergency",
)

CONCERN_KEYWORDS = {
    "CrisisDisclosure": CRISIS_KEYWORDS,
    "ExamStress": ("exam", "exams", "test", "revision", "cramming", "panicking", "anxiety"),
    "StudyPlanningIssue": (
        "syllabus",
        "coursework",
        "module",
        "gpa",
        "advisor",
        "advising",
        "study plan",
        "failing",
        "prerequisite",
    ),
    "TimeManagementIssue": ("time management", "deadline", "timetable", "schedule", "procrastinat", "balance"),
    "AdjustmentDifficulty": (
        "homesick",
        "adjustment",
        "lonely",
        "isolated",
        "transition",
        "first year",
        "freshman",
        "counselling",
        "counseling",
        "confidential",
        "appointment",
        "support service",
        "therapist",
    ),
    "FinancialConcern": ("tuition", "fee", "fees", "bursary", "scholarship", "financial", "money", "rent"),
}


@dataclass
class OntologyMatch:
    concern_uri: str
    concern_title: str
    concern_type: str
    severity: str
    is_crisis: bool
    recommended_resources: List[dict]
    referrals: List[dict]
    query_terms: List[str]


class CounsellingOntologyEngine:
    def __init__(self, ttl_path: str | Path = "ontology/counselling.ttl") -> None:
        self.ttl_path = Path(ttl_path)
        self.graph = Graph()
        self.graph.parse(self.ttl_path, format="turtle")

    @property
    def triple_count(self) -> int:
        return len(self.graph)

    def _literal(self, subject, predicate, default: str = "") -> str:
        val = self.graph.value(subject, predicate)
        return str(val) if val is not None else default

    def _resolve_concern_type(self, concern_node) -> str:
        # Prefer specific subclasses under StudentConcern before falling back to StudentConcern
        direct_types = [
            t
            for t in self.graph.objects(concern_node, RDF.type)
            if str(t).startswith(str(COUNSELLING))
        ]
        for t in direct_types:
            if t != COUNSELLING.StudentConcern:
                return str(t).split("#")[-1]

        for t in direct_types:
            for parent in self.graph.transitive_objects(t, RDFS.subClassOf):
                if parent != COUNSELLING.StudentConcern and str(parent).startswith(str(COUNSELLING)):
                    return str(parent).split("#")[-1]

        return str(direct_types[0]).split("#")[-1] if direct_types else "StudentConcern"

    def _linked_items(self, subject, predicate) -> List[dict]:
        items: List[dict] = []
        for obj in self.graph.objects(subject, predicate):
            items.append(
                {
                    "uri": str(obj),
                    "title": self._literal(obj, COUNSELLING.title, str(obj).split("#")[-1]),
                    "description": self._literal(obj, COUNSELLING.description),
                    "source": self._literal(obj, COUNSELLING.source),
                    "eligibility": self._literal(obj, COUNSELLING.eligibility),
                }
            )
        return items

    @staticmethod
    def _keyword_hit(query_lower: str, kw: str) -> bool:
        escaped = re.escape(kw.lower())
        if kw.endswith("t") and " " not in kw:
            # Stem-like prefix match for terms such as "procrastinat"
            return re.search(rf"\b{escaped}[a-z]*", query_lower) is not None
        return re.search(rf"\b{escaped}\b", query_lower) is not None

    def analyze_query(self, query: str) -> OntologyMatch:
        q_lower = " ".join(query.lower().split())

        matched_key = None
        for key in (
            "CrisisDisclosure",
            "ExamStress",
            "StudyPlanningIssue",
            "TimeManagementIssue",
            "AdjustmentDifficulty",
            "FinancialConcern",
        ):
            if any(self._keyword_hit(q_lower, kw) for kw in CONCERN_KEYWORDS[key]):
                matched_key = key
                break

        if matched_key is None:
            return OntologyMatch(
                concern_uri="",
                concern_title="Unclassified / Ambiguous Concern",
                concern_type="StudentConcern",
                severity="unknown",
                is_crisis=False,
                recommended_resources=[],
                referrals=[],
                query_terms=[],
            )

        concern_node = COUNSELLING[matched_key]
        concern_type = self._resolve_concern_type(concern_node)

        resources = self._linked_items(concern_node, COUNSELLING.recommendsResource)
        referrals = self._linked_items(concern_node, COUNSELLING.requiresReferral)
        referrals.extend(self._linked_items(concern_node, COUNSELLING.supportedBy))

        seen = set()
        unique_referrals = []
        for ref in referrals:
            if ref["uri"] not in seen:
                seen.add(ref["uri"])
                unique_referrals.append(ref)

        expansion_terms = [r["title"] for r in resources] + [r["title"] for r in unique_referrals]

        return OntologyMatch(
            concern_uri=str(concern_node),
            concern_title=self._literal(concern_node, COUNSELLING.title, matched_key),
            concern_type=concern_type,
            severity=self._literal(concern_node, COUNSELLING.severityLevel, "moderate"),
            is_crisis=(matched_key == "CrisisDisclosure"),
            recommended_resources=resources,
            referrals=unique_referrals,
            query_terms=expansion_terms,
        )
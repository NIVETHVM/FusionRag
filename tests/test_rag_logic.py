import sys
import types
import unittest


def install_dependency_stubs():
    chromadb = types.ModuleType("chromadb")
    chromadb.Collection = object
    chromadb.PersistentClient = object

    chromadb_utils = types.ModuleType("chromadb.utils")
    embedding_functions = types.ModuleType("chromadb.utils.embedding_functions")
    chromadb_utils.embedding_functions = embedding_functions

    neo4j = types.ModuleType("neo4j")
    neo4j.Driver = object
    neo4j_exceptions = types.ModuleType("neo4j.exceptions")
    neo4j_exceptions.TransientError = RuntimeError

    sys.modules.setdefault("fitz", types.ModuleType("fitz"))
    sys.modules.setdefault("spacy", types.ModuleType("spacy"))
    sys.modules.setdefault("chromadb", chromadb)
    sys.modules.setdefault("chromadb.utils", chromadb_utils)
    sys.modules.setdefault("chromadb.utils.embedding_functions", embedding_functions)
    sys.modules.setdefault("neo4j", neo4j)
    sys.modules.setdefault("neo4j.exceptions", neo4j_exceptions)


install_dependency_stubs()

from rag.ingest import closest_values, extract_finance_metric_facts
from rag.retriever import detect_metric_terms, fuse_results, rank_metric_row


class RagLogicTests(unittest.TestCase):
    def test_metric_extraction_uses_nearest_values(self):
        pages = [{
            "page": 7,
            "text": "Revenue increased 8% to $383.3 billion in 2023."
        }]

        facts = extract_finance_metric_facts(pages, "demo")
        revenue_values = [f["value"] for f in facts if f["metric"] == "revenue"]

        self.assertIn("$383.3 billion", revenue_values)
        self.assertNotIn("2023", revenue_values)

    def test_closest_values_prefers_metric_value_over_far_percent(self):
        values = closest_values(
            "Revenue increased 8% to $383.3 billion in 2023.",
            "revenue",
            "revenue",
            limit=1,
        )

        self.assertEqual(values, ["$383.3 billion"])

    def test_metric_aliases_match_common_finance_terms(self):
        self.assertIn("revenue", detect_metric_terms("What were net sales in 2024?"))
        self.assertIn("free cash flow", detect_metric_terms("Show FCF for 2024"))
        self.assertIn("research and development", detect_metric_terms("What was R&D expense?"))

    def test_metric_ranking_prefers_requested_year_and_entity_hint(self):
        strong = {
            "year": "2024",
            "evidence": "Europe revenue was $10 billion in 2024.",
            "entity_hints": ["europe"],
            "weight": 10,
        }
        weak = {
            "year": "2023",
            "evidence": "Revenue was $9 billion in 2023.",
            "entity_hints": [],
            "weight": 10,
        }

        self.assertGreater(
            rank_metric_row(strong, {"europe", "revenue"}, ["2024"]),
            rank_metric_row(weak, {"europe", "revenue"}, ["2024"]),
        )

    def test_fusion_keeps_graph_evidence_on_same_page(self):
        vector_results = [{
            "text": "A long page chunk about revenue.",
            "page": 3,
            "similarity_score": 0.81,
        }]
        graph_results = [{
            "text": "Revenue was $383.3 billion.",
            "page": 3,
            "score": 39,
        }]

        fused = fuse_results(vector_results, graph_results)
        self.assertEqual(len(fused["fused_chunks"]), 2)
        self.assertIn("Revenue was $383.3 billion.", fused["context_string"])


if __name__ == "__main__":
    unittest.main()

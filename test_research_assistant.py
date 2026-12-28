import unittest
from unittest.mock import patch

import requests

import research_assistant as ra

SOURCE = ra.Source("Qubit", "https://example.org/qubit", "A qubit is a unit.")
GOOD = {"summary": {"text": "S", "citations": [1]},
        "findings": [{"heading": "H", "text": "T", "citations": [1]}],
        "limitations": []}


class Tests(unittest.TestCase):
    def test_bad_input(self):
        for bad in ("", "   ", "12345", "x" * 501):
            with self.assertRaises(ra.ResearchError):
                ra.validate_question(bad)

    def test_invented_citation_rejected(self):
        bad = {**GOOD, "summary": {"text": "S", "citations": [9]}}
        with self.assertRaises(ra.ResearchError):
            ra.check_answer(bad, 1)

    def test_one_search_failing(self):
        with patch.object(ra, "search_wikipedia", side_effect=requests.Timeout("slow")), \
             patch.object(ra, "search_arxiv", return_value=[SOURCE]):
            sources, warnings = ra.gather_sources("qubit")
        self.assertEqual((len(sources), len(warnings)), (1, 1))

    def test_empty_results(self):
        with patch.object(ra, "make_query", return_value="zzz"), \
             patch.object(ra, "gather_sources", return_value=([], [])):
            with self.assertRaisesRegex(ra.ResearchError, "No results"):
                ra.research("What is zzz?", None)

    def test_full_flow(self):
        with patch.object(ra, "make_query", return_value="qubit"), \
             patch.object(ra, "gather_sources", return_value=([SOURCE], [])), \
             patch.object(ra, "ask_llm", return_value=GOOD):
            result = ra.research("What is a qubit?", None)
        self.assertIn(SOURCE.url, ra.format_text(result))

    def test_arxiv_retries_with_fewer_words(self):
        extra = [ra.Source(f"P{n}", f"https://example.org/{n}", "t") for n in range(4)]
        with patch.object(ra, "fetch_arxiv", side_effect=[[SOURCE], [SOURCE, *extra]]) as fetch, \
             patch.object(ra.time, "sleep"):
            results = ra.search_arxiv("qubit error zzz")
        self.assertEqual([c.args[0] for c in fetch.call_args_list],
                         [["qubit", "error", "zzz"], ["qubit", "error"]])
        self.assertEqual(results, [SOURCE, *extra[:3]])

    def test_arxiv_keeps_results_if_retry_fails(self):
        with patch.object(ra, "fetch_arxiv", side_effect=[[SOURCE], requests.Timeout("slow")]), \
             patch.object(ra.time, "sleep"):
            self.assertEqual(ra.search_arxiv("qubit zzz"), [SOURCE])


if __name__ == "__main__":
    unittest.main()

import unittest
from agentic_local_lab.citations import unsupported_citation_ids

class TestCitations(unittest.TestCase):
    def test_allowed_reference(self):
        self.assertEqual(unsupported_citation_ids("From [context-2026]", {"context-2026"}), set())

    def test_unsupported_reference(self):
        self.assertEqual(unsupported_citation_ids("From [context-2026]", {"rag-2020"}), {"context-2026"})

    def test_multiple_and_repeated_citations(self):
        text = "[rag-2020] and [context-2026] plus [context-2026]"
        self.assertEqual(unsupported_citation_ids(text, {"rag-2020"}), {"context-2026"})

if __name__ == "__main__":
    unittest.main()

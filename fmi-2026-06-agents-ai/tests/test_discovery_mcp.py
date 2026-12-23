import os
import tempfile
import unittest
from unittest.mock import patch
from agentic_local_lab.discovery import arxiv_search_expression, parse_arxiv_atom, search_arxiv
from agentic_local_lab import dashboard_backend as backend

ATOM = b'''<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2401.01234v2</id><title> Example Paper </title>
<summary> Source abstract. </summary><published>2024-01-03T00:00:00Z</published>
<author><name>Test Author</name></author><link title="pdf" href="https://arxiv.org/pdf/2401.01234v2" /></entry>
</feed>'''

class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.old=os.environ.get("LAB_HOME")
        os.environ["LAB_HOME"]=self.temp.name
    def tearDown(self):
        if self.old is None: os.environ.pop("LAB_HOME", None)
        else: os.environ["LAB_HOME"]=self.old
        self.temp.cleanup()
    def test_atom_parse(self):
        items=parse_arxiv_atom(ATOM)
        self.assertEqual(len(items),1)
        self.assertEqual(items[0]["id"],"2401.01234v2")
        self.assertEqual(items[0]["authors"], ["Test Author"])
    def test_query_validation(self):
        self.assertIn("AND",arxiv_search_expression("memory agent"))
        with self.assertRaises(ValueError): arxiv_search_expression("abc", "DROP")
        with self.assertRaises(ValueError): arxiv_search_expression("\n")
    def test_offline_search_and_persistence(self):
        rows=backend.discovery_search("retrieval", "arxiv", 3, offline=True)
        self.assertTrue(rows)
        artifact=backend.save_discovery(rows, "retrieval", "student1")
        self.assertTrue(artifact["artifact"])
        self.assertEqual([],backend.artifact_list("student2"))
    def test_invalid_provider_and_mcp_url(self):
        with self.assertRaises(ValueError): backend.discovery_search("text", "random", 4)
        with self.assertRaises(ValueError): backend.call_research_mcp("text",namespace="demo",offline=True,save=False,url="http://example.org/mcp")
    def test_arxiv_api_mock(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*_): pass
            def read(self,*_): return ATOM
        with patch("agentic_local_lab.discovery.urlopen",return_value=Response()) as get:
            items=search_arxiv("paper",max_results=5)
            self.assertEqual(items[0]["title"],"Example Paper")
            self.assertIn("search_query",get.call_args.args[0].full_url)

if __name__ == "__main__": unittest.main()

"""Offline regression tests for Streamlit backend, no Streamlit installation needed."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentic_local_lab import dashboard_backend as backend


class DashboardBackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("LAB_HOME")
        os.environ["LAB_HOME"] = self.tmp.name

    def tearDown(self):
        if self.old is None:
            os.environ.pop("LAB_HOME", None)
        else:
            os.environ["LAB_HOME"] = self.old
        self.tmp.cleanup()

    def test_namespace_rejects_bad_values(self):
        for val in ("", "../hidden", "bad name", "123/abc", "x"*70):
            with self.assertRaises(ValueError):
                backend.namespace_ok(val)
        self.assertEqual("student_1", backend.namespace_ok("student_1"))

    def test_memory_namespace_and_artifact_checksum(self):
        uid=backend.memory_add("Agent memory has provenance", "class1", "semantic")
        self.assertTrue(uid)
        self.assertTrue(backend.memory_search("memory provenance", "class1"))
        self.assertEqual([], backend.memory_search("memory provenance", "class2"))
        with patch("agentic_local_lab.dashboard_backend.MemoryDB") as fake:
            pass
        from agentic_local_lab.memory import MemoryDB
        db=MemoryDB()
        try:
            saved=db.save_artifact(b"local bytes",namespace="class1")
        finally:
            db.close()
        item=backend.artifact_list("class1")[0]
        self.assertEqual(b"local bytes", backend.artifact_read(item,"class1"))
        with self.assertRaises(PermissionError):
            backend.artifact_read(item,"class2")

    def test_research_offline(self):
        response=backend.run_research("retrieval and memory", "student", True)
        self.assertIn("answer", response)
        self.assertIn("artifact", response)

    def test_disallow_arbitrary_commands(self):
        with self.assertRaises(ValueError):
            backend.run_command(["powershell.exe", "-Command", "echo test"])
        with self.assertRaises(ValueError):
            backend.run_graph(query="ok", resume="not-a-uuid")

    def test_uploaded_payload_limits(self):
        with self.assertRaises(ValueError):
            backend.run_vision(b"", "x.png", namespace="demo", model="test", offline=True)
        with self.assertRaises(ValueError):
            backend.upload_rustfs(b"a", "x.txt", "../unsafe")


if __name__ == "__main__":
    unittest.main()

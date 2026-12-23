import tempfile
import unittest
from pathlib import Path
from agentic_local_lab.memory import MemoryDB
from agentic_local_lab.catalog import load_catalog, find_papers

class CoreTests(unittest.TestCase):
    def test_catalog_search(self):
        docs=load_catalog()
        matches=find_papers(docs,'agent memory reflection')
        self.assertIn('generative-agents-2023',[p['id'] for p in matches])

    def test_persistent_namespaced_memory(self):
        with tempfile.TemporaryDirectory() as d:
            db=MemoryDB(Path(d)/'memory.db')
            db.remember('The laboratory uses Docker and local models',namespace='alice')
            db.remember('The laboratory prefers Python',namespace='bob')
            db.close()
            db=MemoryDB(Path(d)/'memory.db')
            self.assertEqual(len(db.recall('Docker',namespace='alice')),1)
            self.assertEqual(len(db.recall('Docker',namespace='bob')),0)
            db.close()

    def test_namespace_rejects_artifact_from_other_user(self):
        with tempfile.TemporaryDirectory() as d:
            from unittest.mock import patch
            with patch('agentic_local_lab.memory.home',return_value=Path(d)):
                db=MemoryDB(Path(d)/'memory.db')
                row=db.save_artifact(b'hello',namespace='alice')
                self.assertEqual(db.get_artifact(row['id'],namespace='alice'),b'hello')
                with self.assertRaises(KeyError): db.get_artifact(row['id'],namespace='bob')
                db.close()

if __name__ == '__main__': unittest.main()

"""Offline deterministic tests; no Ollama GPU needed."""
import importlib.util
import json
import tempfile
from pathlib import Path
import unittest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('vision_asset_intake', ROOT / 'examples' / 'vision_asset_intake.py')
vision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vision)


class VisionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'asset.png'
        Image.new('RGBA', (1200, 600), (255, 240, 200, 200)).save(self.path)

    def test_preprocess_resizes_and_strips_metadata(self):
        data, info = vision.preprocess_image(self.path, longest_edge=500)
        self.assertEqual(info['processed_size'], [500, 250])
        self.assertTrue(data.startswith(b'\xff\xd8'))
        self.assertEqual(len(info['processed_sha256']), 64)

    def test_validation_requires_exact_schema(self):
        parsed = vision.validate_extraction(vision.offline_fixture())
        self.assertTrue(parsed['needs_review'])
        bad = json.loads(vision.offline_fixture())
        del bad['serial_number']
        with self.assertRaises(ValueError):
            vision.validate_extraction(json.dumps(bad))

    def test_offline_full_pipeline_and_namespace(self):
        from agentic_local_lab.memory import MemoryDB
        from unittest.mock import patch
        with patch.dict('os.environ', {'LAB_HOME': self.temp.name}):
            report = vision.process_image(self.path, offline=True,
                       memory_path=Path(self.temp.name) / 'test.sqlite', namespace='classA')
            self.assertIn('OFFLINE FIXTURE', report['mode'])
            db = MemoryDB(Path(self.temp.name) / 'test.sqlite')
            self.assertTrue(db.get_artifact(report['image_artifact_id'], namespace='classA'))
            with self.assertRaises(KeyError):
                db.get_artifact(report['image_artifact_id'], namespace='classB')
            db.close()

    def test_invalid_file_rejected(self):
        p = Path(self.temp.name) / 'bad.txt'
        p.write_text('this is not an image')
        with self.assertRaises(ValueError):
            vision.preprocess_image(p)

if __name__ == '__main__':
    unittest.main()

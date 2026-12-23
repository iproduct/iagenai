"""Offline unit tests: no running RustFS service and no boto3 dependency needed."""
import importlib.util
import io
import pathlib
import sys
import unittest
from unittest.mock import patch

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / 'examples' / 's3_rustfs_memory.py'
spec = importlib.util.spec_from_file_location('rustfs_storage', EXAMPLE)
mod = importlib.util.module_from_spec(spec)
sys.modules['rustfs_storage'] = mod
spec.loader.exec_module(mod)


class FakeS3:
    def __init__(self):
        self.objects = {}

    def head_bucket(self, Bucket):
        return {}

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):
        return {'Body': io.BytesIO(self.objects[(Bucket, Key)])}


class RustFSDemoTests(unittest.TestCase):
    def test_namespace_restrictions(self):
        for name in ('../escape', 'a/b', '', '_hidden'):
            with self.assertRaises(ValueError):
                mod.require_namespace(name)
        self.assertEqual('student1', mod.require_namespace('student1'))

    def test_store_and_recover_with_fake_s3(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        fake = FakeS3()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(mod, 'configured_client', return_value=fake), patch.object(mod, 'MemoryDB') as db:
                item = mod.put_blob(b'hello rustfs', namespace='student1', filename='notes.txt')
                db.return_value.conn.execute.assert_called_once()
                self.assertEqual(b'hello rustfs', mod.fetch_blob(item['uri'], item['sha256'], 'student1'))
                with self.assertRaises(PermissionError):
                    mod.fetch_blob(item['uri'], item['sha256'], 'student2')
                with self.assertRaises(ValueError):
                    mod.fetch_blob(item['uri'], '0' * 64, 'student1')

    def test_generated_credentials(self):
        file_path = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'configure_rustfs.py'
        spec = importlib.util.spec_from_file_location('rustfs_env', file_path)
        envmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(envmod)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp) / '.env'
            envmod.configure(target)
            generated = target.read_text()
            self.assertIn('S3_ENDPOINT_URL=http://127.0.0.1:9000', generated)
            self.assertIn('S3_ACCESS_KEY_ID=LAB', generated)
            self.assertIn('S3_SECRET_ACCESS_KEY=', generated)
            envmod.configure(target)
            self.assertEqual(generated, target.read_text())


if __name__ == '__main__':
    unittest.main()

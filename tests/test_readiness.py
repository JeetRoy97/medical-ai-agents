"""Offline checks for dataset integrity and truthful readiness reporting."""
import json
from pathlib import Path
import tempfile
import unittest
from workshop.readiness import check_data, save_report

ROOT = Path(__file__).resolve().parents[1]

class ReadinessTests(unittest.TestCase):
    def test_shared_data_is_complete(self):
        result = check_data(ROOT/'data')
        self.assertEqual(result['patients'], 10)
        self.assertEqual(result['status'], 'PASS')

    def test_download_or_qwen_alone_cannot_mark_medgemma_ready(self):
        base = {'gpu': {'available': True}, 'data': {'status':'PASS'},
                'graph': {'status':'PASS'},
                'hf': {'MedGemma 1.5 4B': {'status':'PASS'}},
                'inference': {'model':'Qwen3-VL 4B',
                              'text': {'status':'PASS'}, 'image': {'status':'PASS'}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            self.assertFalse(save_report(path, base, 'offline-test')['ready_for_medgemma'])
            base['inference']['model'] = 'MedGemma 1.5 4B'
            self.assertTrue(save_report(path, base, 'offline-test')['ready_for_medgemma'])
            base['inference'].pop('image')
            self.assertFalse(save_report(path, base, 'offline-test')['ready_for_medgemma'])
            base['inference']['image'] = {'status':'PASS'}
            base['gpu']['available'] = False
            self.assertFalse(save_report(path, base, 'offline-test')['ready_for_medgemma'])
            self.assertNotIn('HF_TOKEN', path.read_text())

if __name__ == '__main__':
    unittest.main()

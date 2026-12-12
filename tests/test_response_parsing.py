"""Gemma response channels must not leak into the displayed answer."""
import unittest
from workshop.readiness import decode_answer

class ResponseParsingTests(unittest.TestCase):
    def test_gemma_uses_prefix_and_returns_only_parsed_final_content(self):
        prefix = object()
        class Processor:
            def decode(self, ids, skip_special_tokens):
                assert skip_special_tokens is False
                return '<channel>thought hidden reasoning <channel>final 90000001'
            def parse_response(self, raw, **kwargs):
                assert kwargs['prefix'] is prefix
                return {'thinking':'hidden reasoning', 'content':'90000001'}
        self.assertEqual(decode_answer(Processor(), [1], prefix, True), '90000001')

    def test_qwen_uses_tokenizer_decode_without_gemma_parser(self):
        class Tokenizer:
            def decode(self, ids, skip_special_tokens):
                assert skip_special_tokens is True
                return ' 90000001 '
        class Processor:
            tokenizer = Tokenizer()
        self.assertEqual(decode_answer(Processor(), [1], None), '90000001')

if __name__ == '__main__':
    unittest.main()

"""Offline unit tests; model and vector-store calls are mocked."""
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

import rag


class RagTests(unittest.TestCase):
    @patch('rag.api', return_value={'embeddings': [[0.1, 0.2]]})
    def test_embed_returns_vectors(self, api):
        self.assertEqual(rag.embed(['sample']), [[0.1, 0.2]])
        api.assert_called_once_with('embed', {
            'model': rag.EMBED, 'input': ['sample'], 'truncate': False,
        })

    @patch('rag.api', return_value={'embeddings': []})
    def test_embed_rejects_missing_vectors(self, _api):
        with self.assertRaises(ValueError):
            rag.embed(['sample'])

    def test_retrieve_rejects_empty_question(self):
        with self.assertRaises(ValueError):
            rag.retrieve(Mock(), '   ')

    @patch('rag.embed', return_value=[[0.1, 0.2]])
    def test_retrieve_preserves_source_metadata(self, _embed):
        collection = Mock()
        collection.count.return_value = 1
        collection.query.return_value = {
            'ids': [['K0001']],
            'metadatas': [[{'page': 2, 'article': 'MADDE 3'}]],
            'documents': [['Example passage']],
            'distances': [[0.25]],
        }
        with contextlib.redirect_stdout(io.StringIO()):
            result = rag.retrieve(collection, 'Example question')
        self.assertEqual(result, [{
            'id': 'K0001', 'page': 2, 'article': 'MADDE 3',
            'text': 'Example passage', 'score': 0.75,
        }])
        self.assertEqual(collection.query.call_args.kwargs['n_results'], 1)

    @patch('rag.api', return_value={'message': {'content': 'Example answer'}})
    def test_answer_passes_sources_to_model(self, api):
        sources = [{'id': 'K0001', 'page': 2, 'article': 'MADDE 3',
                    'text': 'Example passage'}]
        self.assertEqual(rag.answer('Question', sources), 'Example answer')
        endpoint, payload = api.call_args.args
        self.assertEqual(endpoint, 'chat')
        self.assertEqual(payload['model'], rag.LLM)
        self.assertIn('[K0001] PDF s. 2', payload['messages'][1]['content'])
        self.assertIn('Example passage', payload['messages'][1]['content'])
        self.assertIn('Question', payload['messages'][1]['content'])

    @patch('rag.api', return_value={'message': {'content': '  '}})
    def test_answer_rejects_empty_model_response(self, _api):
        with self.assertRaises(ValueError):
            rag.answer('Question', [])


if __name__ == '__main__':
    unittest.main()

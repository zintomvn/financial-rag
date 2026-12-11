import unittest

from src.config import ChunkSpec
from src.core.entities import Document
from src.data.chunking import FixedTokenChunker
from src.evaluation.metrics import document_metrics
from src.evaluation.summarize import percentile
from src.retrieval.document_ranking import order_documents


class WordTokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, tokens, **kwargs):
        return " ".join(tokens)


class ExperimentBehaviorTests(unittest.TestCase):
    def test_multigold_recall_and_duplicate_documents(self):
        result = document_metrics(["X", "A", "A", "B"], {"A", "B"}, ["X", "A", "B"], [1, 3, 5], 10)
        self.assertEqual(result["recall@1"], 0)
        self.assertEqual(result["recall@3"], 1)
        self.assertEqual(result["mrr@10"], 0.5)
        self.assertEqual(document_metrics(["A"], {"A", "B"}, ["A"], [1], 10)["recall@1"], 0.5)

    def test_no_relevant_document_in_cutoff(self):
        result = document_metrics([str(i) for i in range(10)] + ["A"], {"A"}, ["A"], [5], 10)
        self.assertEqual(result["mrr@10"], 0)
        self.assertEqual(result["candidate_recall"], 1)

    def test_chunk_tail_is_not_duplicated(self):
        chunker = FixedTokenChunker(WordTokenizer(), ChunkSpec(4, 2), "config")
        doc = Document("News-A", "0 1 2 3 4 5", "2022-01-01", (), ())
        chunks = list(chunker.split(doc))
        self.assertEqual([(c.token_start, c.token_end) for c in chunks], [(0, 4), (2, 6)])
        self.assertEqual([c.chunk_id for c in chunks], [c.chunk_id for c in chunker.split(doc)])

    def test_reranker_ties_preserve_dense_order(self):
        self.assertEqual(order_documents(["B", "A", "C"], [0.5, 0.5, 0.9], 3), ("C", "B", "A"))

    def test_linear_percentile_uses_query_samples(self):
        self.assertAlmostEqual(percentile([0, 10, 20, 30, 40], 95), 38)


if __name__ == "__main__":
    unittest.main()

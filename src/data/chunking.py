from collections.abc import Iterable
from uuid import NAMESPACE_URL, uuid5

from src.config import ChunkSpec
from src.core.entities import Chunk, Document


class FixedTokenChunker:
    def __init__(self, tokenizer, spec: ChunkSpec, config_id: str):
        self.tokenizer, self.spec, self.config_id = tokenizer, spec, config_id

    def split(self, document: Document) -> Iterable[Chunk]:
        tokens = self.tokenizer.encode(document.text, add_special_tokens=False)
        for ordinal, start in enumerate(range(0, len(tokens), self.spec.size - self.spec.overlap)):
            end = min(start + self.spec.size, len(tokens))
            identifier = str(uuid5(NAMESPACE_URL, f"{self.config_id}:{document.doc_id}:{start}:{end}"))
            yield Chunk(identifier, self.config_id, document.doc_id, ordinal, start, end,
                        self.tokenizer.decode(tokens[start:end], skip_special_tokens=False))
            if end == len(tokens):
                break

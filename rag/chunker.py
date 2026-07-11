"""
chunker.py

Document chunking component for the Ground Truth Knowledge Base.

Responsibilities
----------------
1. Chunk canonical LangChain Documents.
2. Preserve metadata.
3. Annotate chunk metadata.
4. Support multiple chunking strategies.

Author:
Governance-Aware Meta-Cognitive Multi-Agent Framework
"""

from copy import deepcopy
from enum import Enum
from typing import List
import hashlib
import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChunkStrategy(str, Enum):

    RECURSIVE = "recursive"
    MARKDOWN = "markdown"
    SEMANTIC = "semantic"
    FIXED = "fixed"


class KnowledgeChunker:

    def __init__(
        self,
        strategy: ChunkStrategy = ChunkStrategy.RECURSIVE,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):

        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def _generate_chunk_id(self, chunk: Document) -> str:
        """
        Generate a deterministic identifier for a chunk.

        The identifier is stable provided:
            - source document is unchanged
            - chunk text is unchanged
            - chunking configuration is unchanged
        """

        payload = {
            "document_id": chunk.metadata["document_id"],
            "strategy": self.strategy.value,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "content": chunk.page_content,
        }

        digest = hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        return digest

    # ---------------------------------------------------------

    def chunk(
        self,
        documents: List[Document]
    ) -> List[Document]:

        if self.strategy != ChunkStrategy.RECURSIVE:
            raise NotImplementedError(
                f"{self.strategy} not yet implemented."
            )

        chunks = self._splitter.split_documents(documents)

        return self._annotate(chunks)

    # ---------------------------------------------------------

    def _annotate(
        self,
        chunks: List[Document]
    ) -> List[Document]:

        grouped = {}

        for chunk in chunks:

            doc_id = chunk.metadata["document_id"]

            grouped.setdefault(doc_id, []).append(chunk)

        annotated = []

        for doc_id, doc_chunks in grouped.items():

            total = len(doc_chunks)

            for index, chunk in enumerate(doc_chunks):

                chunk = deepcopy(chunk)

                chunk.metadata["chunk_index"] = index

                chunk.metadata["chunk_count"] = total

                chunk.metadata["chunk_strategy"] = self.strategy.value

                chunk.metadata["chunk_size"] = self.chunk_size

                chunk.metadata["chunk_overlap"] = self.chunk_overlap

                chunk.metadata["chunk_id"] = self._generate_chunk_id(chunk)

                annotated.append(chunk)

        return annotated

    # ---------------------------------------------------------

    def summary(self):

        print("=" * 60)
        print("Chunker")
        print("=" * 60)
        print(f"Strategy       : {self.strategy.value}")
        print(f"Chunk Size     : {self.chunk_size}")
        print(f"Chunk Overlap  : {self.chunk_overlap}")
        print("=" * 60)
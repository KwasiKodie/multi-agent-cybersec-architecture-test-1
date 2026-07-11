"""
vectorstore.py

Creates and manages the Chroma vector database.

Responsibilities
----------------
1. Chunk documents.
2. Generate embeddings.
3. Build the Chroma vector store.
4. Persist the database.
5. Reload an existing database.

This module does NOT perform retrieval.

Author:
Governance-Aware Meta-Cognitive Multi-Agent Framework
"""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from rag.chunker import KnowledgeChunker

class KnowledgeVectorStore:

    def __init__(
        self,
        persist_directory: str = Path("./chroma_db").resolve(),
        embedding_model: str = "text-embedding-3-large",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):

        self.persist_directory = persist_directory

        self.embeddings = OpenAIEmbeddings(
            model=embedding_model
        )

        self.splitter = RecursiveCharacterTextSplitter(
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

        self.vectorstore = None

    # -------------------------------------------------------------

    def chunk_documents(
        self,
        documents: List[Document]
    ) -> List[Document]:
        """
        Split documents into semantic chunks.
        """

        return self.splitter.split_documents(documents)

    # -------------------------------------------------------------

    def create(
        self,
        documents: List[Document]
    ) -> Chroma:
        """
        Build a new vector database.
        """
        chunker = KnowledgeChunker() 

        chunks = chunker.chunk(documents)

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=str(self.persist_directory)
        )

        return self.vectorstore

    # -------------------------------------------------------------

    def load(self) -> Chroma:
        """
        Load an existing vector database.
        """

        self.vectorstore = Chroma(
            persist_directory=str(self.persist_directory),
            embedding_function=self.embeddings
        )

        return self.vectorstore

    # -------------------------------------------------------------

    def rebuild(
        self,
        documents: List[Document]
    ):
        """
        Delete and rebuild the vector database.
        """

        db = Path(self.persist_directory)

        if db.exists():

            import shutil

            shutil.rmtree(db)

        return self.create(documents)

    # -------------------------------------------------------------

    def count(self):

        if self.vectorstore is None:

            self.load()

        return self.vectorstore._collection.count()

    # -------------------------------------------------------------

    def info(self):

        if self.vectorstore is None:

            self.load()

        print("=" * 60)

        print("Vector Store")

        print("=" * 60)

        print("Persist directory :", self.persist_directory)

        print("Embedding model   :", self.embeddings.model)

        print("Chunks indexed    :", self.count())

        print("=" * 60)
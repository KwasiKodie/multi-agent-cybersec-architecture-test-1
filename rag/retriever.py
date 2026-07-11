"""
retriever.py

Retrieval layer for the Ground Truth Knowledge Base.

Responsibilities
----------------
1. Connect to the existing Chroma vector database.
2. Retrieve semantically relevant knowledge.
3. Support metadata filtering.
4. Return similarity scores.
5. Preserve metadata for experiment logging.

Author:
Governance-Aware Meta-Cognitive Multi-Agent Framework
"""

from typing import List, Optional

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document


class KnowledgeRetriever:

    def __init__(
        self,
        persist_directory: str,
        embedding_model: str = "text-embedding-3-large",
    ):

        self.embeddings = OpenAIEmbeddings(
            model=embedding_model
        )

        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings
        )

    # -------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: Optional[dict] = None
    ) -> List[Document]:
        """
        Standard semantic retrieval.
        """

        return self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=metadata_filter
        )

    # -------------------------------------------------------------

    def retrieve_with_scores(
        self,
        query: str,
        k: int = 5,
        metadata_filter: Optional[dict] = None
    ):
        """
        Retrieve documents together with similarity scores.
        """

        return self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=metadata_filter
        )

    # -------------------------------------------------------------

    def retrieve_tool_documents(
        self,
        tool: str,
        query: str,
        k: int = 5
    ):
        """
        Retrieve documents for a specific tool.
        """

        return self.retrieve(
            query=query,
            k=k,
            metadata_filter={
                "tool": tool
            }
        )

    # -------------------------------------------------------------

    def retrieve_category(
        self,
        category: str,
        query: str,
        k: int = 5
    ):
        """
        Retrieve by knowledge category.

        Example:

        Tool Parameter

        Failure Example

        Governance Policy

        Output Interpretation
        """

        return self.retrieve(
            query=query,
            k=k,
            metadata_filter={
                "knowledge_category": category
            }
        )

    # -------------------------------------------------------------

    def retrieve_tool_category(
        self,
        tool: str,
        category: str,
        query: str,
        k: int = 5
    ):
        """
        Retrieve by tool and category.
        """

        return self.retrieve(
            query=query,
            k=k,
            metadata_filter={
                "$and": [
                    {"tool": tool},
                    {"knowledge_category": category}
                ]
            }
        )

    # -------------------------------------------------------------

    @staticmethod
    def print_results(results):

        print("=" * 80)

        for i, doc in enumerate(results, start=1):

            print(f"\nResult {i}")

            print("-" * 80)

            print("Document ID:",
                  doc.metadata.get("document_id"))

            print("Title:",
                  doc.metadata.get("title"))

            print("Category:",
                  doc.metadata.get("knowledge_category"))

            print("Tool:",
                  doc.metadata.get("tool"))

            print("Priority:",
                  doc.metadata.get("retrieval_priority"))

            print()

            print(doc.page_content[:500])

            print()

        print("=" * 80)

    # -------------------------------------------------------------

    @staticmethod
    def print_scored_results(results):

        print("=" * 80)

        for i, (doc, score) in enumerate(results, start=1):

            print(f"\nResult {i}")

            print("-" * 80)

            print("Score:", score)

            print("Document:",
                  doc.metadata.get("title"))

            print("Category:",
                  doc.metadata.get("knowledge_category"))

            print("Document ID:",
                  doc.metadata.get("document_id"))

        print("=" * 80)


# ---------------------------------------------------------------------

if __name__ == "__main__":

    retriever = KnowledgeRetriever(
        persist_directory="./chroma_db"
    )

    results = retriever.retrieve_tool_documents(
        tool="ping",
        query="How do I use the -W parameter?",
        k=3
    )

    retriever.print_results(results)
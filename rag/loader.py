"""
loader.py

Loads Ground Truth knowledge documents together with their metadata
for ingestion into the RAG knowledge base.

Author:
PhD Research Project
Governance-Aware Meta-Cognitive Multi-Agent Framework
"""

from pathlib import Path
import json
from typing import List

from langchain_core.documents import Document

from rag.metadata import MetadataManager


class KnowledgeLoader:
    """
    Loads .txt knowledge documents and their corresponding
    .metadata.json files into LangChain Documents.
    """

    def __init__(self, knowledge_directory: str):
        self.knowledge_directory = Path(knowledge_directory)

        if not self.knowledge_directory.exists():
            raise FileNotFoundError(
                f"Knowledge directory not found: {knowledge_directory}"
            )

    # -------------------------------------------------------------

    def load_documents(self) -> List[Document]:
        """
        Load every .txt document together with its metadata.

        Returns
        -------
        List[Document]
        """

        documents = []

        txt_files = sorted(
            self.knowledge_directory.rglob("*.txt")
        )

        for txt_file in txt_files:

            metadata_file = txt_file.with_suffix(".metadata.json")

            if not metadata_file.exists():
                print(
                    f"[WARNING] Missing metadata for {txt_file.name}"
                )
                continue

            with open(
                txt_file,
                "r",
                encoding="utf-8"
            ) as f:

                content = f.read()

            with open(
                metadata_file,
                "r",
                encoding="utf-8"
            ) as f:

                metadata = json.load(f)

            metadata["source"] = str(txt_file)

            document = Document(
                page_content=content,
                metadata=MetadataManager.chroma(metadata)
            )

            documents.append(document)

        return documents

    # -------------------------------------------------------------

    def count_documents(self) -> int:
        """
        Number of knowledge documents.
        """

        return len(
            list(
                self.knowledge_directory.rglob("*.txt")
            )
        )

    # -------------------------------------------------------------

    def available_tools(self) -> List[str]:
        """
        Returns the tool folders found.

        Example:
            ping
            curl
            nmap
        """

        tools = []

        for item in self.knowledge_directory.iterdir():

            if item.is_dir():
                tools.append(item.name)

        return sorted(tools)

    # -------------------------------------------------------------

    def summary(self):

        print("=" * 60)
        print("Knowledge Loader")
        print("=" * 60)
        print(f"Knowledge directory : {self.knowledge_directory}")
        print(f"Tools               : {self.available_tools()}")
        print(f"Documents           : {self.count_documents()}")
        print("=" * 60)


# ---------------------------------------------------------------------

if __name__ == "__main__":

    loader = KnowledgeLoader("knowledge")

    loader.summary()

    docs = loader.load_documents()

    print(f"\nLoaded {len(docs)} documents.\n")

    if docs:
        print("Example metadata:\n")
        print(docs[0].metadata)
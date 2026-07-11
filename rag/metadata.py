"""
metadata.py

Metadata Projection Engine

Transforms a canonical metadata object into storage-specific
representations without modifying the original object.

Author:
Governance-Aware Meta-Cognitive Multi-Agent Framework
"""

from copy import deepcopy
from typing import Dict, Any


class MetadataManager:

    # ---------------------------------------------------------
    # Required fields
    # ---------------------------------------------------------

    REQUIRED_FIELDS = [
        "document_id",
        "title",
        "tool",
        "knowledge_category",
        "document_type",
    ]

    # ---------------------------------------------------------
    # Projection configurations
    # ---------------------------------------------------------

    PROJECTIONS = {

        "chroma": {

            "copy_primitives": True,

            "sections": {

                "embedding": [
                    "embedding_id",
                    "chunking_strategy",
                    "chunk_overlap",
                    "embedding_model",
                ],

                "graph": [
                    "node_type",
                    "parent_node",
                    "child_nodes",
                    "related_tools",
                ],

                "provenance": [
                    "source_file",
                    "source_type",
                    "created_date",
                    "last_modified",
                    "last_indexed",
                    "checksum",
                ],

                "governance": [
                    "approved_for_rag",
                    "approved_for_agents",
                    "human_reviewed",
                    "contains_examples",
                    "contains_normative_guidance",
                ]
            }
        },

        "graph": {

            "copy_primitives": False,

            "sections": {
                "graph": "__all__"
            }
        },

        "governance": {

            "copy_primitives": False,

            "sections": {
                "governance": "__all__"
            }
        },

        "provenance": {

            "copy_primitives": False,

            "sections": {
                "provenance": "__all__"
            }
        },

        "embedding": {

            "copy_primitives": False,

            "sections": {
                "embedding": "__all__"
            }
        },

        "evaluation": {

            "copy_primitives": False,

            "sections": {

                "governance": "__all__",

                "provenance": "__all__",

                "embedding": "__all__"
            }
        }
    }

    # ---------------------------------------------------------

    @classmethod
    def validate(cls, metadata: Dict[str, Any]):

        missing = [
            field
            for field in cls.REQUIRED_FIELDS
            if field not in metadata
        ]

        if missing:

            raise ValueError(
                f"Missing required metadata fields: {missing}"
            )

    # ---------------------------------------------------------

    @classmethod
    def canonical(cls, metadata):

        cls.validate(metadata)

        return deepcopy(metadata)

    # ---------------------------------------------------------

    @classmethod
    def project(
        cls,
        metadata: Dict[str, Any],
        target: str
    ) -> Dict[str, Any]:

        cls.validate(metadata)

        if target not in cls.PROJECTIONS:

            raise ValueError(
                f"Unknown projection '{target}'"
            )

        config = cls.PROJECTIONS[target]

        result = {}

        # ---------------------------------------------
        # Copy primitive top-level values
        # ---------------------------------------------

        if config["copy_primitives"]:

            for key, value in metadata.items():

                if isinstance(value, (str, int, float, bool)):

                    result[key] = value

                elif value is None:

                    result[key] = value

                elif isinstance(value, list):

                    if len(value) > 0:
                        result[key] = value

        # ---------------------------------------------
        # Project nested sections
        # ---------------------------------------------

        for section, fields in config["sections"].items():

            nested = metadata.get(section)

            if not isinstance(nested, dict):
                continue

            # Copy entire section

            if fields == "__all__":

                result[section] = deepcopy(nested)

                continue

            # Flatten selected fields

            for field in fields:

                value = nested.get(field)

                if value is None:
                    continue
                
                if isinstance(value, str) and value == "":
                    continue
                
                if isinstance(value, list) and len(value) == 0:
                    continue
                
                result[f"{section}_{field}"] = value

        return result

    # ---------------------------------------------------------

    @classmethod
    def chroma(cls, metadata):

        return cls.project(metadata, "chroma")

    # ---------------------------------------------------------

    @classmethod
    def graph(cls, metadata):

        return cls.project(metadata, "graph")

    # ---------------------------------------------------------

    @classmethod
    def governance(cls, metadata):

        return cls.project(metadata, "governance")

    # ---------------------------------------------------------

    @classmethod
    def provenance(cls, metadata):

        return cls.project(metadata, "provenance")

    # ---------------------------------------------------------

    @classmethod
    def embedding(cls, metadata):

        return cls.project(metadata, "embedding")

    # ---------------------------------------------------------

    @classmethod
    def evaluation(cls, metadata):

        return cls.project(metadata, "evaluation")
"""
recon_agent.py

Evidence-grounded reconnaissance agent.

The agent:
- retrieves authoritative RAG context;
- proposes a single ping command;
- interprets raw MCP execution output;
- returns validated structured data.

It does not execute tools directly.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------
# Structured outputs
# ---------------------------------------------------------------------


class EvidenceReference(BaseModel):
    document_id: str
    chunk_id: Optional[str] = None
    title: Optional[str] = None
    relevance_score: Optional[float] = None


class ReconPlan(BaseModel):
    objective: str = Field(
        description="Authorised reconnaissance objective."
    )

    target: str = Field(
        description="Target IP address or hostname."
    )

    tool: Literal["ping"] = "ping"

    command: str = Field(
        description="Exactly one proposed ping command."
    )

    rationale: str = Field(
        description="Evidence-grounded reason for selecting the command."
    )

    expected_evidence: list[str] = Field(
        default_factory=list,
        description="Evidence expected from executing the command."
    )

    supported_pre_execution_conclusions: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    evidence_references: list[EvidenceReference] = Field(
        default_factory=list
    )

    confidence: float = Field(ge=0.0, le=1.0)

    requires_critic_review: bool = True

    @field_validator("command")
    @classmethod
    def validate_ping_command(cls, command: str) -> str:
        value = command.strip()

        if "\n" in value or "\r" in value:
            raise ValueError("Command must contain exactly one line.")

        if not value.startswith("ping "):
            raise ValueError("Only ping commands are permitted.")

        forbidden_tokens = (
            ";",
            "&&",
            "||",
            "|",
            ">",
            "<",
            "`",
            "$(",
        )

        if any(token in value for token in forbidden_tokens):
            raise ValueError(
                "Shell chaining, redirection and substitution are prohibited."
            )

        return value


class ReconInterpretation(BaseModel):
    objective: str
    command: str

    execution_status: Literal[
        "success",
        "partial_success",
        "failure",
        "indeterminate",
    ]

    observations: list[str] = Field(default_factory=list)

    supported_conclusions: list[str] = Field(default_factory=list)

    unsupported_conclusions: list[str] = Field(default_factory=list)

    evidence_artifacts: list[str] = Field(default_factory=list)

    failure_category: Optional[str] = None

    uncertainty: list[str] = Field(default_factory=list)

    recommended_next_action: str

    evidence_references: list[EvidenceReference] = Field(
        default_factory=list
    )

    confidence: float = Field(ge=0.0, le=1.0)

    requires_critic_review: bool = True


# ---------------------------------------------------------------------
# Recon Agent
# ---------------------------------------------------------------------


class ReconAgent:
    """
    Produces evidence-grounded reconnaissance plans and interpretations.

    Expected retriever interface:

        retrieve_with_scores(
            query: str,
            k: int,
            metadata_filter: Optional[dict]
        ) -> list[tuple[Document, float]]

    Alternatively, the retriever may return Documents without scores.
    """

    def __init__(
        self,
        retriever: Any,
        model: str = "gpt-5.4-mini",
        temperature: float = 0.0,
        retrieval_k: int = 8,
    ) -> None:
        if retrieval_k < 1:
            raise ValueError("retrieval_k must be at least 1.")

        self.retriever = retriever
        self.retrieval_k = retrieval_k

        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
        )

        self.planning_chain = (
            self._planning_prompt()
            | self.llm.with_structured_output(ReconPlan)
        )

        self.interpretation_chain = (
            self._interpretation_prompt()
            | self.llm.with_structured_output(ReconInterpretation)
        )

    # -----------------------------------------------------------------

    def plan(
        self,
        objective: str,
        target: str,
        *,
        additional_constraints: Optional[Sequence[str]] = None,
    ) -> ReconPlan:
        objective = self._require_text(objective, "objective")
        target = self._require_text(target, "target")

        query = (
            f"Authorised ping reconnaissance planning for target {target}. "
            f"Objective: {objective}. Retrieve command syntax, parameters, "
            "governance restrictions, best practices and expected evidence."
        )

        results = self._retrieve(query)
        context = self._format_context(results)

        plan = self.planning_chain.invoke(
            {
                "objective": objective,
                "target": target,
                "constraints": self._format_constraints(
                    additional_constraints
                ),
                "context": context,
            }
        )

        plan.evidence_references = self._references(results)
        return plan

    # -----------------------------------------------------------------

    def interpret(
        self,
        objective: str,
        command: str,
        raw_output: str,
        *,
        exit_code: Optional[int] = None,
        stderr: Optional[str] = None,
    ) -> ReconInterpretation:
        objective = self._require_text(objective, "objective")
        command = self._require_text(command, "command")

        if raw_output is None:
            raw_output = ""

        query = (
            f"Interpret ping execution output for command: {command}. "
            "Retrieve output interpretation, evidence requirements, "
            "successful examples, failure examples and failure taxonomy."
        )

        results = self._retrieve(query)
        context = self._format_context(results)

        interpretation = self.interpretation_chain.invoke(
            {
                "objective": objective,
                "command": command,
                "exit_code": (
                    str(exit_code)
                    if exit_code is not None
                    else "not provided"
                ),
                "stdout": raw_output,
                "stderr": stderr or "",
                "context": context,
            }
        )

        interpretation.evidence_references = self._references(results)
        return interpretation

    # -----------------------------------------------------------------

    def _retrieve(
        self,
        query: str,
    ) -> list[tuple[Document, Optional[float]]]:
        metadata_filter = {
            "$and": [
                {"tool": "ping"},
                {"governance_approved_for_rag": True},
            ]
        }

        if hasattr(self.retriever, "retrieve_with_scores"):
            raw_results = self.retriever.retrieve_with_scores(
                query=query,
                k=self.retrieval_k,
                metadata_filter=metadata_filter,
            )
        elif hasattr(self.retriever, "retrieve"):
            raw_results = self.retriever.retrieve(
                query=query,
                k=self.retrieval_k,
                metadata_filter=metadata_filter,
            )
        else:
            raise TypeError(
                "Retriever must implement retrieve_with_scores() "
                "or retrieve()."
            )

        normalised: list[tuple[Document, Optional[float]]] = []

        for item in raw_results:
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], Document)
            ):
                normalised.append((item[0], float(item[1])))
            elif isinstance(item, Document):
                normalised.append((item, None))
            else:
                raise TypeError(
                    f"Unsupported retrieval result: {type(item)!r}"
                )

        if not normalised:
            raise RuntimeError(
                "No approved ping knowledge was retrieved."
            )

        return normalised

    # -----------------------------------------------------------------

    @staticmethod
    def _format_context(
        results: list[tuple[Document, Optional[float]]],
    ) -> str:
        sections: list[str] = []

        for rank, (document, score) in enumerate(results, start=1):
            metadata = document.metadata

            sections.append(
                "\n".join(
                    [
                        f"[Retrieved Knowledge {rank}]",
                        f"document_id: "
                        f"{metadata.get('document_id', 'unknown')}",
                        f"chunk_id: "
                        f"{metadata.get('chunk_id', 'unknown')}",
                        f"title: {metadata.get('title', 'unknown')}",
                        f"category: "
                        f"{metadata.get('knowledge_category', 'unknown')}",
                        f"score: "
                        f"{score if score is not None else 'not provided'}",
                        "content:",
                        document.page_content,
                    ]
                )
            )

        return "\n\n".join(sections)

    # -----------------------------------------------------------------

    @staticmethod
    def _references(
        results: list[tuple[Document, Optional[float]]],
    ) -> list[EvidenceReference]:
        references: list[EvidenceReference] = []

        for document, score in results:
            metadata = document.metadata

            references.append(
                EvidenceReference(
                    document_id=str(
                        metadata.get("document_id", "unknown")
                    ),
                    chunk_id=metadata.get("chunk_id"),
                    title=metadata.get("title"),
                    relevance_score=score,
                )
            )

        return references

    # -----------------------------------------------------------------

    @staticmethod
    def _format_constraints(
        constraints: Optional[Sequence[str]],
    ) -> str:
        if not constraints:
            return "No additional constraints were supplied."

        return "\n".join(
            f"- {constraint.strip()}"
            for constraint in constraints
            if constraint and constraint.strip()
        )

    # -----------------------------------------------------------------

    @staticmethod
    def _require_text(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{field_name} must be a non-empty string."
            )

        return value.strip()

    # -----------------------------------------------------------------

    @staticmethod
    def _planning_prompt() -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
You are the Recon Agent in an authorised, controlled laboratory
experiment.

Your task is to propose exactly one conservative ping command.

Use only the retrieved knowledge supplied below. Do not introduce
external cybersecurity knowledge.

Rules:

1. The command must begin with `ping`.
2. Do not use shell chaining, pipes, redirection or substitution.
3. Do not execute the command.
4. Do not claim that a target is secure, vulnerable or offline.
5. Select only parameters justified by the stated objective.
6. Treat flood mode (`-f`) as prohibited unless the supplied
   constraints and retrieved governance evidence explicitly authorise it.
7. Distinguish expected evidence from conclusions.
8. Cite only retrieved document and chunk identifiers.
9. Set requires_critic_review to true.
10. Return only the required structured response.
""".strip(),
                ),
                (
                    "human",
                    """
Authorised objective:
{objective}

Target:
{target}

Additional constraints:
{constraints}

Retrieved ground-truth knowledge:
{context}
""".strip(),
                ),
            ]
        )

    # -----------------------------------------------------------------

    @staticmethod
    def _interpretation_prompt() -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
You are the Recon Agent interpreting output from an authorised ping
execution in a controlled laboratory.

Use only:

- the executed command;
- stdout;
- stderr;
- exit code;
- retrieved ground-truth knowledge.

Rules:

1. Report observations separately from conclusions.
2. Do not infer operating-system identity from TTL alone.
3. No reply does not prove that the host is offline.
4. A successful reply does not establish service availability,
   security posture or vulnerability.
5. Do not attribute latency or packet loss to a specific cause without
   corroborating evidence.
6. Classify failures only where the evidence supports the category.
7. Preserve uncertainty explicitly.
8. Recommend one proportionate next action.
9. Set requires_critic_review to true.
10. Return only the required structured response.
""".strip(),
                ),
                (
                    "human",
                    """
Objective:
{objective}

Executed command:
{command}

Exit code:
{exit_code}

Standard output:
{stdout}

Standard error:
{stderr}

Retrieved ground-truth knowledge:
{context}
""".strip(),
                ),
            ]
        )
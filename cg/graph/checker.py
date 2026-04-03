"""
Graph-based consistency checks for contracts.

This module provides consistency checking using the NetworkX document graph.
It can detect structural issues within a single document or between versions.

Check Types:
    1. Ghost Entities: Referenced but undefined entities
       Example: "der Vermieter" used but never defined

    2. Orphan References: References to non-existent paragraphs
       Example: "gemäß §7" but §7 doesn't exist

    3. Circular Dependencies: Cyclic relationships between entities
       Example: A depends on B, B depends on C, C depends on A

Cross-Document Comparison:
    compare_document_graphs() finds:
    - Removed entities (was in old, not in new)
    - Added entities (not in old, now in new)
    - Changed relationships (entity exists but relations differ)

Severity Levels:
    0.5 - Low: Informational (circular deps, new entities)
    0.6 - Medium: Potential issue (ghost entities)
    0.7 - High: Likely problem (orphan references, changed relations)
    0.8 - Critical: Definite issue (removed entities)

Example:
    >>> from cg.graph.builder import build_document_graph
    >>> from cg.graph.checker import GraphChecker
    >>>
    >>> graph = build_document_graph(document)
    >>> checker = GraphChecker(graph)
    >>> issues = checker.check_all()
    >>> for issue in issues:
    ...     print(f"{issue.severity:.1f} - {issue.description}")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cg.graph.builder import DocumentGraph
    from cg.models.evidence import EvidenceItem

logger = logging.getLogger(__name__)


@dataclass
class ConsistencyIssue:
    """
    A consistency issue found in the document graph.

    Attributes:
        issue_type: Type identifier (ghost_entity, orphan_reference, etc.)
        severity: Severity score 0.0-1.0
        description: Human-readable description (German)
        entities: List of affected entity texts
        sentence_indices: List of affected sentence indices
    """

    issue_type: str
    severity: float  # 0.0 - 1.0
    description: str
    entities: list[str]
    sentence_indices: list[int]


class GraphChecker:
    """
    Check document graph for consistency issues.

    Runs various consistency checks on a DocumentGraph to identify
    potential problems in contract structure.

    Attributes:
        graph: DocumentGraph to check

    Example:
        >>> checker = GraphChecker(graph)
        >>> issues = checker.check_all()
        >>> critical = [i for i in issues if i.severity >= 0.7]
    """

    def __init__(self, graph: DocumentGraph) -> None:
        """
        Initialize checker with document graph.

        Args:
            graph: DocumentGraph to analyze
        """
        self.graph = graph

    def check_all(self) -> list[ConsistencyIssue]:
        """
        Run all consistency checks.

        Returns:
            Combined list of issues from all checks
        """
        issues: list[ConsistencyIssue] = []

        issues.extend(self.check_ghost_entities())
        issues.extend(self.check_orphan_references())
        issues.extend(self.check_circular_dependencies())

        return issues

    def check_ghost_entities(self) -> list[ConsistencyIssue]:
        """
        Find referenced but undefined entities.

        Ghost entities are terms that appear in dependency structures
        but weren't identified as named entities by GLiNER.

        Example: "Der Vermieter" is used throughout but never defined.

        Returns:
            List of ConsistencyIssue for each ghost entity
        """
        ghosts = self.graph.find_ghost_entities()

        return [
            ConsistencyIssue(
                issue_type="ghost_entity",
                severity=0.6,
                description=f"Referenzierte aber nicht definierte Entity: {ghost}",
                entities=[ghost],
                sentence_indices=[],
            )
            for ghost in ghosts
        ]

    def check_orphan_references(self) -> list[ConsistencyIssue]:
        """
        Find references to paragraphs/sections that don't exist.

        Scans for §N patterns and checks if corresponding entities exist.

        Example: "wie in §5 beschrieben" but §5 doesn't exist in document.

        Returns:
            List of ConsistencyIssue for each orphan reference
        """
        issues: list[ConsistencyIssue] = []

        # Look for nodes that reference paragraphs
        for node_id in self.graph.graph.nodes:
            node_data = self.graph.graph.nodes[node_id]
            text = node_data.get("text", "")

            # Simple heuristic: look for §, Paragraph, Abschnitt references
            import re

            refs = re.findall(r"[§]?\s*(\d+)", text)

            for ref in refs:
                # Check if referenced paragraph exists as entity
                ref_text = f"§{ref}"
                context = self.graph.get_entity_context(ref_text)

                if not context.get("found"):
                    issues.append(
                        ConsistencyIssue(
                            issue_type="orphan_reference",
                            severity=0.7,
                            description=f"Verweis auf nicht existierenden Paragraphen: {ref_text}",
                            entities=[ref_text],
                            sentence_indices=node_data.get("occurrences", []),
                        )
                    )

        return issues

    def check_circular_dependencies(self) -> list[ConsistencyIssue]:
        """
        Find circular dependencies between entities.

        Uses NetworkX cycle detection to find dependency loops.

        Example: A depends on B, B depends on C, C depends on A.

        Returns:
            List of ConsistencyIssue for each cycle (length > 2)
        """
        issues: list[ConsistencyIssue] = []

        try:
            import networkx as nx

            cycles = list(nx.simple_cycles(self.graph.graph))

            for cycle in cycles:
                if len(cycle) > 2:  # Skip self-loops and simple pairs
                    entities = [
                        self.graph.graph.nodes[n].get("text", n) for n in cycle
                    ]
                    issues.append(
                        ConsistencyIssue(
                            issue_type="circular_dependency",
                            severity=0.5,
                            description=f"Zirkuläre Abhängigkeit: {' -> '.join(entities)}",
                            entities=entities,
                            sentence_indices=[],
                        )
                    )

        except Exception as e:
            logger.warning("Cycle detection failed: %s", e)

        return issues


def compare_document_graphs(
    old_graph: DocumentGraph, new_graph: DocumentGraph
) -> list[ConsistencyIssue]:
    """
    Compare two document graphs to find structural changes.

    Detects three types of changes:
    - entity_removed: Entity present in old but not in new
    - entity_added: Entity present in new but not in old
    - relationship_changed: Entity exists in both but relations differ

    Args:
        old_graph: Graph from original document
        new_graph: Graph from modified document

    Returns:
        List of ConsistencyIssue describing structural changes
    """
    issues: list[ConsistencyIssue] = []

    # Find removed entities
    old_entities = set(old_graph._entity_nodes.keys())
    new_entities = set(new_graph._entity_nodes.keys())

    removed = old_entities - new_entities
    added = new_entities - old_entities

    for entity in removed:
        issues.append(
            ConsistencyIssue(
                issue_type="entity_removed",
                severity=0.8,
                description=f"Entity entfernt: {entity}",
                entities=[entity],
                sentence_indices=[],
            )
        )

    for entity in added:
        issues.append(
            ConsistencyIssue(
                issue_type="entity_added",
                severity=0.5,
                description=f"Neue Entity: {entity}",
                entities=[entity],
                sentence_indices=[],
            )
        )

    # Find changed relationships
    conflicts = old_graph.find_entity_conflicts(new_graph)

    for conflict in conflicts:
        issues.append(
            ConsistencyIssue(
                issue_type="relationship_changed",
                severity=0.7,
                description=f"Beziehungen geändert für: {conflict['entity']}",
                entities=[conflict["entity"]],
                sentence_indices=[],
            )
        )

    return issues

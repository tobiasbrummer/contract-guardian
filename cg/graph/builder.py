"""
NetworkX graph builder for document analysis.

This module builds a graph representation of contract documents where:
- Nodes: Entities (named entities), Sentences, Key Terms
- Edges: Dependencies (syntactic), References, Co-occurrences, Contains

Graph Structure:
    The graph is a directed graph (DiGraph) with three node types:
    - entity: Named entities extracted by GLiNER (person, organization, etc.)
    - sentence: Document sentences (truncated for display)
    - term: Key terms from dependency relations

    Edge types:
    - dependency: Syntactic dependency from SpaCy
    - reference: Cross-reference between entities
    - cooccurrence: Entities appearing in same context
    - contains: Sentence → Entity relationship

Use Cases:
    1. Ghost Entity Detection: Find terms referenced but never defined
    2. Entity Conflict Detection: Compare entities between document versions
    3. Dependency Analysis: Understand relationships between contract parties
    4. Cross-Reference Validation: Ensure referenced paragraphs exist

Example:
    >>> from cg.graph.builder import build_document_graph
    >>> graph = build_document_graph(document)
    >>> ghosts = graph.find_ghost_entities()
    >>> context = graph.get_entity_context("Vermieter")

Note:
    Requires TokenInfo with dependency annotations from grammar_checker.py.
    Entities should be pre-extracted and stored in SentenceInfo.entities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import networkx as nx

    from cg.models.document import DocumentInfo, SentenceInfo

logger = logging.getLogger(__name__)


@dataclass
class NodeData:
    """
    Data associated with a graph node.

    Attributes:
        node_type: Type of node (entity, sentence, or term)
        text: Display text for the node
        sentence_idx: Index of containing sentence (-1 if N/A)
        entity_type: Entity type from GLiNER (empty for non-entities)
        metadata: Additional metadata dict
    """

    node_type: Literal["entity", "sentence", "term"]
    text: str
    sentence_idx: int = -1
    entity_type: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EdgeData:
    """
    Data associated with a graph edge.

    Attributes:
        edge_type: Type of relationship
        relation: Dependency relation label (e.g., "nsubj", "dobj")
        weight: Edge weight for algorithms (default 1.0)
        sentence_idx: Sentence where relationship was found
    """

    edge_type: Literal["dependency", "reference", "cooccurrence", "contains"]
    relation: str = ""
    weight: float = 1.0
    sentence_idx: int = -1


class DocumentGraph:
    """
    NetworkX-based document graph for entity and dependency analysis.

    Builds a directed graph from document structure, enabling:
    - Entity relationship visualization
    - Ghost entity detection (undefined references)
    - Cross-document comparison
    - Dependency chain analysis

    Attributes:
        graph: NetworkX DiGraph with nodes and edges
        _entity_nodes: Mapping from normalized entity text to node ID
        _sentence_nodes: Mapping from sentence index to node ID

    Example:
        >>> graph = DocumentGraph()
        >>> graph.add_sentence(0, "Der Vermieter...")
        >>> graph.add_entity("Vermieter", "person", 0)
        >>> graph.add_entity_sentence_link("Vermieter", 0)
        >>> ghosts = graph.find_ghost_entities()
    """

    def __init__(self) -> None:
        """Initialize empty document graph."""
        import networkx as nx

        self.graph: nx.DiGraph = nx.DiGraph()
        self._entity_nodes: dict[str, str] = {}  # entity_text -> node_id
        self._sentence_nodes: dict[int, str] = {}  # sentence_idx -> node_id

    def add_entity(
        self,
        text: str,
        entity_type: str,
        sentence_idx: int,
    ) -> str:
        """
        Add an entity node to the graph.

        Entities are deduplicated by normalized text (lowercase, stripped).
        Multiple occurrences are tracked in the node's 'occurrences' list.

        Args:
            text: Entity text (e.g., "Max Müller")
            entity_type: Entity type from GLiNER (e.g., "person")
            sentence_idx: Index of sentence containing this entity

        Returns:
            Node ID for the entity (format: "entity:normalized_text")
        """
        # Normalize entity text for deduplication
        normalized = text.lower().strip()

        if normalized in self._entity_nodes:
            node_id = self._entity_nodes[normalized]
            # Update metadata to track all occurrences
            if "occurrences" not in self.graph.nodes[node_id]:
                self.graph.nodes[node_id]["occurrences"] = []
            self.graph.nodes[node_id]["occurrences"].append(sentence_idx)
            return node_id

        node_id = f"entity:{normalized}"
        self.graph.add_node(
            node_id,
            node_type="entity",
            text=text,
            entity_type=entity_type,
            occurrences=[sentence_idx],
        )
        self._entity_nodes[normalized] = node_id

        return node_id

    def add_sentence(self, idx: int, text: str) -> str:
        """
        Add a sentence node to the graph.

        Args:
            idx: Sentence index in document
            text: Full sentence text (truncated to 100 chars for display)

        Returns:
            Node ID for the sentence (format: "sentence:idx")
        """
        node_id = f"sentence:{idx}"
        self.graph.add_node(
            node_id,
            node_type="sentence",
            text=text[:100],  # Truncate for display
            sentence_idx=idx,
        )
        self._sentence_nodes[idx] = node_id
        return node_id

    def add_dependency(
        self,
        source_text: str,
        target_text: str,
        relation: str,
        sentence_idx: int,
    ) -> None:
        """
        Add a dependency edge between entities/terms.

        Creates term nodes if they don't exist as entities.

        Args:
            source_text: Head word text
            target_text: Dependent word text
            relation: Dependency relation (e.g., "nsubj", "dobj")
            sentence_idx: Sentence where dependency was found
        """
        source_id = self._get_or_create_term(source_text, sentence_idx)
        target_id = self._get_or_create_term(target_text, sentence_idx)

        self.graph.add_edge(
            source_id,
            target_id,
            edge_type="dependency",
            relation=relation,
            sentence_idx=sentence_idx,
        )

    def add_entity_sentence_link(self, entity_text: str, sentence_idx: int) -> None:
        """
        Link an entity to its containing sentence.

        Creates a "contains" edge from sentence to entity.

        Args:
            entity_text: Entity text (must exist in graph)
            sentence_idx: Sentence index (must exist in graph)
        """
        normalized = entity_text.lower().strip()

        if normalized not in self._entity_nodes:
            return

        if sentence_idx not in self._sentence_nodes:
            return

        entity_id = self._entity_nodes[normalized]
        sentence_id = self._sentence_nodes[sentence_idx]

        self.graph.add_edge(
            sentence_id,
            entity_id,
            edge_type="contains",
        )

    def _get_or_create_term(self, text: str, sentence_idx: int) -> str:
        """
        Get or create a term node.

        If text matches an existing entity, returns entity node.
        Otherwise creates a new term node.

        Args:
            text: Term text
            sentence_idx: Sentence where term appears

        Returns:
            Node ID (entity:* or term:*)
        """
        normalized = text.lower().strip()

        # Check if it's an entity
        if normalized in self._entity_nodes:
            return self._entity_nodes[normalized]

        # Create term node
        node_id = f"term:{normalized}"
        if node_id not in self.graph:
            self.graph.add_node(
                node_id,
                node_type="term",
                text=text,
                occurrences=[sentence_idx],
            )
        else:
            if "occurrences" not in self.graph.nodes[node_id]:
                self.graph.nodes[node_id]["occurrences"] = []
            self.graph.nodes[node_id]["occurrences"].append(sentence_idx)

        return node_id

    # === Analysis Methods ===

    def find_ghost_entities(self) -> list[str]:
        """
        Find referenced but undefined entities.

        Ghost entities are terms that appear in dependency relations
        but were never explicitly identified as named entities by GLiNER.
        Common in contracts: "der Vermieter", "die Partei"

        Returns:
            List of ghost entity texts
        """
        ghosts: list[str] = []

        for node_id in self.graph.nodes:
            if not node_id.startswith("term:"):
                continue

            # Check if this term is referenced but never linked to entity
            node_data = self.graph.nodes[node_id]
            in_degree = self.graph.in_degree(node_id)
            out_degree = self.graph.out_degree(node_id)

            # Heuristic: Terms that are targets of dependencies but not entities
            if in_degree > 0 or out_degree > 0:
                # Check if similar entity exists
                term_text = node_data.get("text", "").lower()
                has_entity = any(
                    term_text in ent for ent in self._entity_nodes
                )
                if not has_entity:
                    ghosts.append(node_data.get("text", node_id))

        return ghosts

    def find_entity_conflicts(
        self, other_graph: DocumentGraph
    ) -> list[dict[str, Any]]:
        """
        Find entities that appear in both documents with different relations.

        Compares outgoing relationships for common entities to detect
        changes in how entities relate to other contract elements.

        Args:
            other_graph: Graph from another document version

        Returns:
            List of conflict dicts with entity, old_relations, new_relations
        """
        conflicts: list[dict[str, Any]] = []

        # Find common entities
        common_entities = set(self._entity_nodes.keys()) & set(
            other_graph._entity_nodes.keys()
        )

        for entity in common_entities:
            self_node = self._entity_nodes[entity]
            other_node = other_graph._entity_nodes[entity]

            # Compare outgoing relations
            self_rels = {
                (self.graph.nodes[t].get("text", t), d.get("relation", ""))
                for _, t, d in self.graph.out_edges(self_node, data=True)
            }
            other_rels = {
                (other_graph.graph.nodes[t].get("text", t), d.get("relation", ""))
                for _, t, d in other_graph.graph.out_edges(other_node, data=True)
            }

            if self_rels != other_rels:
                conflicts.append({
                    "entity": entity,
                    "old_relations": list(self_rels),
                    "new_relations": list(other_rels),
                })

        return conflicts

    def get_entity_context(self, entity_text: str) -> dict[str, Any]:
        """
        Get all context for an entity (sentences, relations).

        Args:
            entity_text: Entity text to look up

        Returns:
            Dict with keys:
            - found: Whether entity exists
            - entity: Node data if found
            - incoming: List of incoming edges
            - outgoing: List of outgoing edges
        """
        normalized = entity_text.lower().strip()

        if normalized not in self._entity_nodes:
            return {"found": False}

        node_id = self._entity_nodes[normalized]
        node_data = dict(self.graph.nodes[node_id])

        # Get related nodes
        predecessors = [
            {
                "node": p,
                "edge": dict(self.graph.edges[p, node_id]),
            }
            for p in self.graph.predecessors(node_id)
        ]
        successors = [
            {
                "node": s,
                "edge": dict(self.graph.edges[node_id, s]),
            }
            for s in self.graph.successors(node_id)
        ]

        return {
            "found": True,
            "entity": node_data,
            "incoming": predecessors,
            "outgoing": successors,
        }

    def to_dict(self) -> dict[str, Any]:
        """
        Export graph as dictionary for serialization.

        Returns:
            NetworkX node-link format dict
        """
        import networkx as nx

        return nx.node_link_data(self.graph)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentGraph:
        """
        Import graph from dictionary.

        Args:
            data: NetworkX node-link format dict

        Returns:
            Reconstructed DocumentGraph with indices rebuilt
        """
        import networkx as nx

        graph = cls()
        graph.graph = nx.node_link_graph(data)

        # Rebuild indices
        for node_id in graph.graph.nodes:
            node_data = graph.graph.nodes[node_id]
            if node_id.startswith("entity:"):
                text = node_data.get("text", "").lower().strip()
                graph._entity_nodes[text] = node_id
            elif node_id.startswith("sentence:"):
                idx = node_data.get("sentence_idx", -1)
                if idx >= 0:
                    graph._sentence_nodes[idx] = node_id

        return graph


def build_document_graph(doc: DocumentInfo) -> DocumentGraph:
    """
    Build a graph from a DocumentInfo.

    Extracts structure from:
    - Entities: SentenceInfo.entities (from GLiNER)
    - Dependencies: TokenInfo.dep and TokenInfo.head_idx (from SpaCy)

    Args:
        doc: DocumentInfo with sentences, entities, and tokens

    Returns:
        Populated DocumentGraph ready for analysis
    """
    graph = DocumentGraph()

    for sent in doc.sentences:
        # Add sentence node
        graph.add_sentence(sent.idx, sent.text)

        # Add entities
        for entity in sent.entities:
            graph.add_entity(entity.text, entity.ent_type, sent.idx)
            graph.add_entity_sentence_link(entity.text, sent.idx)

        # Add dependencies from tokens
        for token in sent.tokens:
            if token.dep and token.head_idx >= 0 and token.head_idx != token.in_sentence_idx:
                # Find head token
                head_token = next(
                    (t for t in sent.tokens if t.in_sentence_idx == token.head_idx),
                    None,
                )
                if head_token:
                    graph.add_dependency(
                        head_token.text,
                        token.text,
                        token.dep,
                        sent.idx,
                    )

    return graph

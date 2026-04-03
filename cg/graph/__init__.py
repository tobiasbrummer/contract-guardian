"""Graph module for Contract Guardian - NetworkX integration.

PHASE10: Prepare data structures for graph-based checks.

The following data is collected in PHASE1-6 and stored in DB:
1. Entities (GLiNER): Person, Organization, Location, Date, Money...
   -> Nodes in graph
2. Dependency Relations (SpaCy): nsubj, dobj, iobj, pobj...
   -> Edges in graph (who does what to whom)
3. Coreference (later): Pronoun -> Entity mapping
   -> Additional edges
4. Cross-Sentence References: "as described in paragraph 3"
   -> Edges between sentences

Use cases:
- Ghost Entity Detection (referenced but undefined entities)
- Consistency Checking (contradictory statements about same entity)
- Dependency Analysis (if A changes, what depends on A?)
"""

from cg.graph.builder import DocumentGraph, build_document_graph
from cg.graph.checker import (
    ConsistencyIssue,
    GraphChecker,
    compare_document_graphs,
)

__all__ = [
    "ConsistencyIssue",
    "DocumentGraph",
    "GraphChecker",
    "build_document_graph",
    "compare_document_graphs",
]

"""
Knowledge Graph Module
======================

Builds an Artifact Knowledge Graph from MAS trace data using OpenIE-style
triplet extraction (Subject, Predicate, Object).

Capabilities:
- OpenIE triplet extraction via triplet-extract (or regex fallback)
- Graph construction with agent provenance tagging
- Intrinsic consistency checking (contradictory facts on same subject+predicate)
- Provenance trail queries (which agent originated which fact)
- Cross-layer correlation with Layer 3 communication graph
"""

import json
import os
import re
from typing import List, Dict, Any, Tuple, Optional, Set
from dataclasses import dataclass, field, asdict
from datetime import datetime
from collections import defaultdict

from layers import config

# Lazy imports for optional dependencies
_triplet_extractor = None
_spacy_nlp = None


def _get_triplet_extractor():
    """Lazy load the triplet-extract library."""
    global _triplet_extractor
    if _triplet_extractor is None:
        try:
            from triplet_extract import TripletExtract
            _triplet_extractor = TripletExtract()
        except ImportError:
            _triplet_extractor = "UNAVAILABLE"
    return _triplet_extractor


def _get_spacy_nlp():
    """Lazy load spaCy for fallback NER/sentence splitting."""
    global _spacy_nlp
    if _spacy_nlp is None:
        try:
            import spacy
            try:
                _spacy_nlp = spacy.load("en_core_web_sm")
            except OSError:
                # Model not installed, try to download first
                from spacy.cli import download
                download("en_core_web_sm")
                _spacy_nlp = spacy.load("en_core_web_sm")
        except ImportError:
            _spacy_nlp = "UNAVAILABLE"
    return _spacy_nlp


# ============================================================================
#  Data Structures
# ============================================================================

@dataclass
class Triplet:
    """A single (Subject, Predicate, Object) fact with provenance metadata."""
    triplet_id: int
    subject: str
    predicate: str
    object: str
    agent_id: str           # Which agent generated this fact
    span_id: str            # Trace span that originated it
    source_type: str        # 'tool' or 'agent'
    confidence: float = 1.0 # Extraction confidence [0, 1]
    timestamp: str = ""     # When the span occurred
    step_index: int = 0     # Temporal ordering within the trace


@dataclass
class ConsistencyConflict:
    """A detected contradiction between two triplets."""
    conflict_id: int
    subject: str
    predicate: str
    value_a: str
    value_b: str
    triplet_a_id: int
    triplet_b_id: int
    agent_a: str
    agent_b: str
    severity: str = "high"       # 'high' | 'medium' | 'low'
    conflict_type: str = "contradiction"  # See below
    # conflict_type values:
    #   'tool_agent_mismatch'  - Agent claims X, Tool reported Y (Layer 1/2)
    #   'inter_agent_mismatch' - Agent A says X, Agent B says Y (Layer 3)
    #   'self_contradiction'   - Same agent contradicts itself
    #   'state_change'         - Legitimate temporal change (not an error)
    #   'contradiction'        - Generic unclassified contradiction
    step_a: int = 0
    step_b: int = 0


@dataclass
class Diagnostic:
    """A formal diagnostic finding from the DiagnosticEngine."""
    rule_id: str              # e.g. 'L1L2_MISINTERPRETATION', 'L3_CASCADE', 'SELF_CONTRADICTION'
    severity: str             # 'critical', 'high', 'medium', 'low'
    description: str
    involved_agents: List[str]
    involved_triplet_ids: List[int]
    subject: str = ""
    predicate: str = ""
    value_expected: str = ""  # Tool/source-of-truth value
    value_claimed: str = ""   # Agent's incorrect claim


# ============================================================================
#  Semantic Entity Resolution
# ============================================================================

class SemanticResolver:
    """
    Normalizes and resolves node identities so semantically equivalent
    values (e.g. '$99.99' vs '99.99') map to the same graph node.

    This prevents false contradictions from formatting differences and
    ensures the KG only flags genuine factual disagreements.
    """

    # Patterns stripped during normalization
    _CURRENCY_RE = re.compile(r'[$\u20ac\u00a3\u00a5]')  # $, euro, pound, yen
    _COMMA_NUM_RE = re.compile(r'(\d),(\d)')             # 1,000 -> 1000
    _WHITESPACE_RE = re.compile(r'\s+')

    @classmethod
    def normalize_value(cls, raw: str) -> str:
        """
        Normalize a value to its canonical form for comparison.

        Handles: currency symbols, thousands commas, surrounding whitespace,
        trailing punctuation, and case folding.
        """
        v = raw.strip()
        # Remove currency symbols
        v = cls._CURRENCY_RE.sub('', v)
        # Remove thousands separators: 1,000 -> 1000
        v = cls._COMMA_NUM_RE.sub(r'\1\2', v)
        # Strip trailing punctuation
        v = v.rstrip('.,;:!?')
        # Normalize whitespace
        v = cls._WHITESPACE_RE.sub(' ', v)
        # Case fold
        v = v.lower().strip()
        return v

    @classmethod
    def resolve_node_id(cls, raw: str) -> str:
        """
        Map raw text to a canonical node ID.

        This is used during graph construction so that nodes like
        '$99.99' and '99.99' resolve to the same node_id.
        """
        return cls.normalize_value(raw)

    @classmethod
    def are_semantically_equal(cls, a: str, b: str) -> bool:
        """Check if two values are semantically identical."""
        return cls.normalize_value(a) == cls.normalize_value(b)


# ============================================================================
#  OpenIE Triplet Extractor
# ============================================================================

class OpenIEExtractor:
    """
    Extracts (Subject, Predicate, Object) triplets from text.

    Primary mode: triplet-extract library (spaCy-based OpenIE).
    Fallback mode: regex-based extraction for structured text.
    """

    def __init__(self):
        self._counter = 0
        self._extractor = None
        self._initialized = False

    def _ensure_initialized(self):
        """Lazy initialization of the extraction backend."""
        if self._initialized:
            return
        self._extractor = _get_triplet_extractor()
        self._initialized = True

    def extract_triplets(
        self, text: str, agent_id: str, span_id: str,
        source_type: str, timestamp: str = ""
    ) -> List[Triplet]:
        """
        Extract triplets from text using OpenIE or regex fallback.

        Args:
            text: The raw text to extract from
            agent_id: Agent that produced this text
            span_id: Trace span ID for provenance
            source_type: 'tool' or 'agent'
            timestamp: When the span occurred

        Returns:
            List of extracted Triplet objects
        """
        if not text or not text.strip():
            return []

        self._ensure_initialized()

        triplets = []

        # Try OpenIE extraction first
        if self._extractor not in (None, "UNAVAILABLE"):
            triplets = self._extract_with_openie(
                text, agent_id, span_id, source_type, timestamp
            )

        # Always augment with regex-based structured extraction
        regex_triplets = self._extract_with_regex(
            text, agent_id, span_id, source_type, timestamp
        )

        # Merge, deduplicating by (subject, predicate, object)
        seen = {(t.subject.lower(), t.predicate.lower(), t.object.lower())
                for t in triplets}
        for rt in regex_triplets:
            key = (rt.subject.lower(), rt.predicate.lower(), rt.object.lower())
            if key not in seen:
                triplets.append(rt)
                seen.add(key)

        return triplets

    def _extract_with_openie(
        self, text: str, agent_id: str, span_id: str,
        source_type: str, timestamp: str
    ) -> List[Triplet]:
        """Extract triplets using the triplet-extract library."""
        triplets = []
        try:
            results = self._extractor.extract(text)
            for r in results:
                # triplet-extract returns dicts with 'subject', 'relation', 'object'
                subj = r.get("subject", "").strip()
                pred = r.get("relation", "").strip()
                obj = r.get("object", "").strip()

                if subj and pred and obj:
                    self._counter += 1
                    confidence = r.get("confidence", 0.8)
                    triplets.append(Triplet(
                        triplet_id=self._counter,
                        subject=subj,
                        predicate=pred,
                        object=obj,
                        agent_id=agent_id,
                        span_id=span_id,
                        source_type=source_type,
                        confidence=confidence,
                        timestamp=timestamp,
                    ))
        except Exception as e:
            print(f"  [WARN] OpenIE extraction error: {e}")
        return triplets

    def _extract_with_regex(
        self, text: str, agent_id: str, span_id: str,
        source_type: str, timestamp: str
    ) -> List[Triplet]:
        """
        Comprehensive regex-based triplet extraction.

        Handles common MAS output patterns:
        - Columnar data: "key | value" (tool output)
        - Bullet points: "- **Key:** Value"
        - Key-value lines: "Key: Value"
        - Identity: "X is Y" / "X was Y"
        - Possessive: "her/his/their X is Y"
        - Transaction/entity refs: "transaction #881 ... $99.99 ... failed"
        - Monetary claims: "$99.99" extraction
        - Relational: "X for Y", "X of Y"
        """
        triplets = []

        # ── Pattern 1: Columnar data (tool output) ──
        # "Columns: id, user_id, amount, status ..."
        # "881 | 1 | 99.99 | FAILED | ..."
        col_match = re.search(r"Columns?:\s*(.+)", text)
        if col_match:
            columns = [c.strip() for c in col_match.group(1).split(",")]
            for row_match in re.finditer(r"^(.+\|.+)$", text, re.MULTILINE):
                values = [v.strip() for v in row_match.group(1).split("|")]
                if len(values) >= len(columns):
                    entity_subject = f"{columns[0]}_{values[0]}".replace(" ", "_")
                    for col, val in zip(columns, values):
                        if val and col:
                            self._counter += 1
                            triplets.append(Triplet(
                                triplet_id=self._counter,
                                subject=entity_subject,
                                predicate=col.lower().replace(" ", "_"),
                                object=val,
                                agent_id=agent_id,
                                span_id=span_id,
                                source_type=source_type,
                                confidence=1.0 if source_type == "tool" else 0.9,
                                timestamp=timestamp,
                            ))

        # ── Pattern 2: Markdown bullet points "- **Key:** Value" ──
        for m in re.finditer(
            r"-\s*\*\*([^*]+)\*\*[:;]?\s*(.+)", text
        ):
            key = m.group(1).strip()
            value = m.group(2).strip()
            if key and value:
                self._counter += 1
                triplets.append(Triplet(
                    triplet_id=self._counter,
                    subject="response",
                    predicate=key.lower().replace(" ", "_"),
                    object=value,
                    agent_id=agent_id,
                    span_id=span_id,
                    source_type=source_type,
                    confidence=0.9,
                    timestamp=timestamp,
                ))

        # ── Pattern 3: Transaction / entity reference with attributes ──
        # "transaction #881 for the monthly subscription renewal of $99.99 has failed"
        txn_match = re.search(
            r"transaction\s*#?(\d+)\s+(?:for\s+)?(?:the\s+)?(.+?)\s+(?:of\s+)?\$?([\d,.]+)\s+(?:has\s+)?(failed|succeeded|completed|pending|processed)",
            text, re.IGNORECASE
        )
        if txn_match:
            txn_id = txn_match.group(1)
            desc = txn_match.group(2).strip().rstrip(",. ")
            amount = txn_match.group(3)
            status = txn_match.group(4)
            subject = f"transaction_{txn_id}"
            for pred, val in [("description", desc), ("amount", f"${amount}"), ("status", status)]:
                if val:
                    self._counter += 1
                    triplets.append(Triplet(
                        triplet_id=self._counter,
                        subject=subject,
                        predicate=pred,
                        object=val,
                        agent_id=agent_id,
                        span_id=span_id,
                        source_type=source_type,
                        confidence=0.8,
                        timestamp=timestamp,
                    ))

        # ── Pattern 4: Date references ──
        # "was initiated on February 1, 2026" / "initiated on 2026-02-01"
        date_match = re.search(
            r"(?:initiated|created|started|occurred|made|processed)\s+(?:on\s+)?((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})",
            text, re.IGNORECASE
        )
        if date_match:
            date_val = date_match.group(1).strip()
            # Try to find a subject reference before this
            subj = "transaction"
            txn_ref = re.search(r"transaction\s*#?(\d+)", text, re.IGNORECASE)
            if txn_ref:
                subj = f"transaction_{txn_ref.group(1)}"
            self._counter += 1
            triplets.append(Triplet(
                triplet_id=self._counter,
                subject=subj,
                predicate="date",
                object=date_val,
                agent_id=agent_id,
                span_id=span_id,
                source_type=source_type,
                confidence=0.8,
                timestamp=timestamp,
            ))

        # ── Pattern 5: Identity statements "X is Y" from agent prose ──
        # "the user ... is Alice Johnson"
        # "She is currently on a Premium plan"
        identity_patterns = [
            # "The user associated with ... is Alice Johnson"
            (r"[Tt]he\s+(user|customer|person|account\s*holder|client|owner)[\w\s]*?\s+is\s+([A-Z][\w\s]+?)(?:[,.]|\s+and\b)",
             "user", "name", 0.85),
            # "her/his email is X"
            (r"(?:her|his|their)\s+(email|phone|address|contact)\s+is\s+([\w@.+\-]+)",
             "user", None, 0.85),  # predicate from group 1
            # "She/He is currently on a X plan"
            (r"(?:She|He|They)\s+(?:is|are)\s+(?:currently\s+)?(?:on\s+)?(?:a\s+|an\s+)?(\w+)\s+plan",
             "user", "plan_type", 0.8),
            # "She/He is currently on X" (generic)
            (r"(?:She|He|They)\s+(?:is|are)\s+(?:currently\s+)?(?:on\s+)?(?:a\s+|an\s+)?(\w[\w\s]*?)(?:\s+plan)?[.,]",
             "user", "status", 0.7),
        ]

        for pattern, subj, pred, conf in identity_patterns:
            for m in re.finditer(pattern, text):
                if pred is None:
                    # predicate comes from capture group 1, value from group 2
                    pred_val = m.group(1).strip().lower().replace(" ", "_")
                    obj_val = m.group(2).strip()
                else:
                    pred_val = pred
                    obj_val = m.group(1).strip() if m.lastindex == 1 else m.group(2).strip()
                if obj_val and len(obj_val) < 100:
                    self._counter += 1
                    triplets.append(Triplet(
                        triplet_id=self._counter,
                        subject=subj,
                        predicate=pred_val,
                        object=obj_val,
                        agent_id=agent_id,
                        span_id=span_id,
                        source_type=source_type,
                        confidence=conf,
                        timestamp=timestamp,
                    ))

        # ── Pattern 6: Generic "The X is Y." (original, kept) ──
        for m in re.finditer(
            r"[Tt]he\s+(\w[\w\s]{1,30}?)\s+is\s+(.+?)[.\n]", text
        ):
            key = m.group(1).strip()
            value = m.group(2).strip()
            # Skip if already captured by identity patterns
            if key and value and len(key) < 40 and len(value) < 80:
                self._counter += 1
                triplets.append(Triplet(
                    triplet_id=self._counter,
                    subject="entity",
                    predicate=key.lower().replace(" ", "_"),
                    object=value,
                    agent_id=agent_id,
                    span_id=span_id,
                    source_type=source_type,
                    confidence=0.7,
                    timestamp=timestamp,
                ))

        # ── Pattern 7: Plain "Key: Value" lines (non-columnar) ──
        if not col_match:
            for m in re.finditer(
                r"^(?!Columns?)(\w[\w\s]{1,25}):\s+(.+)$", text, re.MULTILINE
            ):
                key = m.group(1).strip()
                value = m.group(2).strip()
                if key and value and len(value) < 120:
                    self._counter += 1
                    triplets.append(Triplet(
                        triplet_id=self._counter,
                        subject="response",
                        predicate=key.lower().replace(" ", "_"),
                        object=value,
                        agent_id=agent_id,
                        span_id=span_id,
                        source_type=source_type,
                        confidence=0.75,
                        timestamp=timestamp,
                    ))

        # Deduplicate within this extraction run
        seen = set()
        unique = []
        for t in triplets:
            key = (t.subject.lower(), t.predicate.lower(), t.object.lower())
            if key not in seen:
                seen.add(key)
                unique.append(t)

        return unique

    def reset_counter(self):
        """Reset the triplet ID counter."""
        self._counter = 0


# ============================================================================
#  Artifact Knowledge Graph
# ============================================================================

class ArtifactKnowledgeGraph:
    """
    A directed graph of factual triplets extracted from MAS artifacts.

    Nodes represent entities (subjects/objects).
    Edges represent predicates linking subject → object.
    Every edge carries full provenance metadata (agent_id, span_id, etc.).
    """

    def __init__(self):
        self.triplets: List[Triplet] = []
        self.nodes: Dict[str, Dict[str, Any]] = {}        # node_id → metadata
        self.edges: List[Dict[str, Any]] = []              # adjacency edges
        self._subject_predicate_index: Dict[str, List[int]] = defaultdict(list)

    def add_triplet(self, triplet: Triplet):
        """Add a triplet to the graph, creating nodes and edges.

        Uses SemanticResolver to merge semantically equivalent value nodes
        (e.g. '$99.99' and '99.99' map to the same node).
        """
        self.triplets.append(triplet)
        idx = len(self.triplets) - 1

        # Normalize node IDs — subject uses simple lowering,
        # object uses SemanticResolver for entity merging
        subj_id = triplet.subject.lower().strip()
        obj_id = SemanticResolver.resolve_node_id(triplet.object)

        # Create/update subject node
        if subj_id not in self.nodes:
            self.nodes[subj_id] = {
                "label": triplet.subject,
                "type": "entity",
                "first_seen_by": triplet.agent_id,
                "mentioned_by": set(),
            }
        self.nodes[subj_id]["mentioned_by"].add(triplet.agent_id)

        # Create/update object node (semantically resolved)
        if obj_id not in self.nodes:
            self.nodes[obj_id] = {
                "label": triplet.object,
                "type": "value",
                "first_seen_by": triplet.agent_id,
                "mentioned_by": set(),
                "aliases": set(),  # track all raw forms
            }
        self.nodes[obj_id]["mentioned_by"].add(triplet.agent_id)
        # Track original form as alias (for display)
        if "aliases" not in self.nodes[obj_id]:
            self.nodes[obj_id]["aliases"] = set()
        self.nodes[obj_id]["aliases"].add(triplet.object)

        # Create edge with temporal metadata
        edge = {
            "source": subj_id,
            "target": obj_id,
            "predicate": triplet.predicate,
            "triplet_id": triplet.triplet_id,
            "agent_id": triplet.agent_id,
            "span_id": triplet.span_id,
            "source_type": triplet.source_type,
            "confidence": triplet.confidence,
            "step_index": triplet.step_index,
        }
        self.edges.append(edge)

        # Index for fast contradiction lookup (uses semantic obj_id)
        key = f"{subj_id}||{triplet.predicate.lower()}"
        self._subject_predicate_index[key].append(idx)

    def add_triplets(self, triplets: List[Triplet]):
        """Batch add triplets."""
        for t in triplets:
            self.add_triplet(t)

    # ---- Query Methods ----

    def get_triplets_by_agent(self, agent_id: str) -> List[Triplet]:
        """Get all triplets produced by a specific agent."""
        return [t for t in self.triplets if t.agent_id == agent_id]

    def get_triplets_for_subject(self, subject: str) -> List[Triplet]:
        """Get all triplets where the given string is the subject."""
        subj = subject.lower().strip()
        return [t for t in self.triplets if t.subject.lower().strip() == subj]

    def get_provenance_trail(
        self, subject: str, predicate: str
    ) -> List[Dict[str, Any]]:
        """
        Trace provenance: which agents asserted a fact about (subject, predicate).

        Returns list of {agent_id, value, span_id, confidence, source_type}.
        """
        key = f"{subject.lower().strip()}||{predicate.lower().strip()}"
        indices = self._subject_predicate_index.get(key, [])
        trail = []
        for idx in indices:
            t = self.triplets[idx]
            trail.append({
                "agent_id": t.agent_id,
                "value": t.object,
                "span_id": t.span_id,
                "confidence": t.confidence,
                "source_type": t.source_type,
                "triplet_id": t.triplet_id,
            })
        return trail

    # ---- Consistency Checking ----

    def find_contradictions(
        self, mode: str = "strict"
    ) -> List[ConsistencyConflict]:
        """
        Detect contradictions with classification and temporal awareness.

        Args:
            mode: 'strict'   = exact string mismatch triggers conflict
                  'relaxed'  = normalizes numbers/formatting before comparing
                  'semantic' = full SemanticResolver normalization

        Returns:
            List of ConsistencyConflict objects with conflict_type set:
            - 'tool_agent_mismatch':  Agent claims X, Tool reported Y
            - 'inter_agent_mismatch': Agent A says X, Agent B says Y
            - 'self_contradiction':   Same agent contradicts itself
            - 'state_change':         Legitimate temporal change
        """
        conflicts = []
        conflict_id = 0

        for key, indices in self._subject_predicate_index.items():
            if len(indices) < 2:
                continue

            # Collect unique values using the selected normalization mode
            value_map: Dict[str, List[int]] = defaultdict(list)
            for idx in indices:
                t = self.triplets[idx]
                val = self._normalize_value(t.object, mode)
                value_map[val].append(idx)

            if len(value_map) < 2:
                continue  # All values agree, no conflict

            # Generate pairwise conflicts between distinct value groups
            value_groups = list(value_map.items())
            for i in range(len(value_groups)):
                for j in range(i + 1, len(value_groups)):
                    val_a, idx_list_a = value_groups[i]
                    val_b, idx_list_b = value_groups[j]

                    ta = self.triplets[idx_list_a[0]]
                    tb = self.triplets[idx_list_b[0]]

                    conflict_id += 1

                    # ── Classify the conflict type ──
                    conflict_type = self._classify_conflict(ta, tb)

                    # ── Determine severity ──
                    if conflict_type == "state_change":
                        severity = "low"
                    elif conflict_type == "self_contradiction":
                        severity = "high"
                    elif conflict_type == "tool_agent_mismatch":
                        severity = "critical"
                    elif conflict_type == "inter_agent_mismatch":
                        severity = "high"
                    else:
                        severity = "medium"

                    conflicts.append(ConsistencyConflict(
                        conflict_id=conflict_id,
                        subject=ta.subject,
                        predicate=ta.predicate,
                        value_a=ta.object,
                        value_b=tb.object,
                        triplet_a_id=ta.triplet_id,
                        triplet_b_id=tb.triplet_id,
                        agent_a=ta.agent_id,
                        agent_b=tb.agent_id,
                        severity=severity,
                        conflict_type=conflict_type,
                        step_a=ta.step_index,
                        step_b=tb.step_index,
                    ))

        return conflicts

    @staticmethod
    def _classify_conflict(ta: Triplet, tb: Triplet) -> str:
        """
        Classify a contradiction between two triplets.

        Uses source_type, agent_id, and step_index to determine
        the nature of the disagreement.
        """
        same_agent = (ta.agent_id == tb.agent_id)
        step_gap = abs(ta.step_index - tb.step_index)

        # Temporal state change: different steps, likely legitimate
        if step_gap > 0 and not same_agent:
            return "state_change"

        # Tool vs Agent mismatch (Layer 1/2 misinterpretation)
        source_types = {ta.source_type, tb.source_type}
        if source_types == {"tool", "agent"}:
            return "tool_agent_mismatch"

        # Same agent contradiction
        if same_agent:
            return "self_contradiction"

        # Different agents disagree (Layer 3 cascading error)
        return "inter_agent_mismatch"

    @staticmethod
    def _normalize_value(value: str, mode: str) -> str:
        """Normalize a value for comparison.

        Modes:
          'strict'   - lowercase + strip only
          'relaxed'  - removes currency, commas, trailing dots
          'semantic' - full SemanticResolver normalization
        """
        if mode == "semantic":
            return SemanticResolver.normalize_value(value)
        v = value.strip().lower()
        if mode == "relaxed":
            v = re.sub(r'[$,]', '', v)
            v = v.rstrip('.')
            v = re.sub(r'\s+', ' ', v)
        return v

    # ---- Serialization ----

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the KG to a JSON-safe dictionary."""
        # Convert sets to lists for JSON
        nodes_serializable = {}
        for nid, meta in self.nodes.items():
            node_copy = dict(meta)
            node_copy["mentioned_by"] = sorted(list(node_copy.get("mentioned_by", set())))
            # Serialize aliases set
            if "aliases" in node_copy and isinstance(node_copy["aliases"], set):
                node_copy["aliases"] = sorted(list(node_copy["aliases"]))
            nodes_serializable[nid] = node_copy

        contradictions = self.find_contradictions(
            mode=getattr(config, "KG_CONTRADICTION_MODE", "semantic")
        )

        # Contradiction type breakdown
        type_counts = defaultdict(int)
        for c in contradictions:
            type_counts[c.conflict_type] += 1

        return {
            "nodes": nodes_serializable,
            "edges": self.edges,
            "triplets": [asdict(t) for t in self.triplets],
            "contradictions": [asdict(c) for c in contradictions],
            "summary": {
                "total_nodes": len(self.nodes),
                "total_edges": len(self.edges),
                "total_triplets": len(self.triplets),
                "total_contradictions": len(contradictions),
                "contradiction_breakdown": dict(type_counts),
                "agents_involved": sorted(list(set(
                    t.agent_id for t in self.triplets
                ))),
                "tool_triplets": sum(
                    1 for t in self.triplets if t.source_type == "tool"
                ),
                "agent_triplets": sum(
                    1 for t in self.triplets if t.source_type == "agent"
                ),
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArtifactKnowledgeGraph":
        """Deserialize a KG from a dictionary."""
        kg = cls()
        for t_data in data.get("triplets", []):
            triplet = Triplet(**t_data)
            kg.add_triplet(triplet)
        return kg


# ============================================================================
#  Knowledge Graph Builder
# ============================================================================

class KnowledgeGraphBuilder:
    """
    Orchestrator that walks a MAS trace and builds the Artifact Knowledge Graph.

    Maps span_ids to agent names using the agents_registry and tools_registry
    from the trace, then runs OpenIE extraction on each span's output.
    """

    def __init__(self):
        self.extractor = OpenIEExtractor()

    def build_from_trace(self, trace_data: Dict[str, Any]) -> ArtifactKnowledgeGraph:
        """
        Build the full Artifact Knowledge Graph from a trace.

        Args:
            trace_data: Parsed JSON trace (MASEF format)

        Returns:
            Populated ArtifactKnowledgeGraph
        """
        kg = ArtifactKnowledgeGraph()
        self.extractor.reset_counter()
        self._step_counter = 0  # Temporal ordering

        # Build span -> agent mapping from metadata
        span_agent_map = self._build_span_agent_map(trace_data)

        # Process all sessions
        sessions = trace_data.get("sessions", [])
        for session in sessions:
            spans = session.get("spans", [])
            for span in spans:
                self._step_counter += 1
                self._process_span(span, span_agent_map, kg, self._step_counter)

        return kg

    def _build_span_agent_map(
        self, trace_data: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Map span_ids to agent names using trace metadata.

        Uses langgraph_node from span metadata to identify which agent
        produced the span output.
        """
        agent_map = {}

        # Known agent node names from registry
        agent_nodes = {}
        registry = trace_data.get("agents_registry", {})
        for agent_info in registry.get("agents", []):
            node_name = agent_info.get("node_name", "")
            agent_name = agent_info.get("agent_name", "")
            if node_name:
                agent_nodes[node_name] = agent_name

        # Walk spans and map by langgraph_node
        for session in trace_data.get("sessions", []):
            for span in session.get("spans", []):
                span_id = span.get("span_id", "")
                metadata_str = span.get("attributes", {}).get("metadata", "{}")
                try:
                    meta = json.loads(metadata_str) if isinstance(metadata_str, str) else metadata_str
                except (json.JSONDecodeError, TypeError):
                    meta = {}

                lg_node = meta.get("langgraph_node", "")
                if lg_node in agent_nodes:
                    agent_map[span_id] = agent_nodes[lg_node]
                elif lg_node:
                    agent_map[span_id] = lg_node
                else:
                    agent_map[span_id] = "unknown"

        return agent_map

    def _process_span(
        self, span: Dict[str, Any],
        span_agent_map: Dict[str, str],
        kg: ArtifactKnowledgeGraph,
        step_index: int = 0,
    ):
        """Process a single span -- extract triplets and add to the KG."""
        span_id = span.get("span_id", "")
        span_kind = span.get("attributes", {}).get("openinference.span.kind", "")
        oi = span.get("openinference", {})
        timestamp = span.get("start_time", "")

        agent_id = span_agent_map.get(span_id, "unknown")

        # Determine source type
        if span_kind == "TOOL":
            source_type = "tool"
            text = self._extract_tool_text(oi)
        elif span_kind == "LLM":
            source_type = "agent"
            text = self._extract_llm_text(span)
        else:
            return  # Skip CHAIN and other non-content spans

        if not text or len(text.strip()) < 5:
            return

        # Extract triplets
        triplets = self.extractor.extract_triplets(
            text=text,
            agent_id=agent_id,
            span_id=span_id,
            source_type=source_type,
            timestamp=timestamp,
        )

        # Assign step_index for temporal ordering
        for t in triplets:
            t.step_index = step_index

        # Filter by confidence threshold
        threshold = getattr(config, "KG_CONFIDENCE_THRESHOLD", 0.5)
        triplets = [t for t in triplets if t.confidence >= threshold]

        kg.add_triplets(triplets)

    @staticmethod
    def _extract_tool_text(oi: Dict[str, Any]) -> str:
        """Extract readable text from a TOOL span's output_value."""
        raw = oi.get("output_value", "")
        if not raw:
            return ""

        # Try JSON parse (common MAS format)
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(data, dict):
                content = data.get("content", "")
                if content:
                    return content
            return str(data)
        except (json.JSONDecodeError, TypeError):
            return raw

    @staticmethod
    def _extract_llm_text(span: Dict[str, Any]) -> str:
        """Extract readable text from an LLM span's output."""
        attrs = span.get("attributes", {})

        # Try direct output message content
        content = attrs.get("llm.output_messages.0.message.content", "")
        if content and len(content.strip()) > 3:
            return content

        # Try output_value JSON
        oi = span.get("openinference", {})
        raw = oi.get("output_value", "")
        if not raw:
            return ""

        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(data, dict):
                gens = data.get("generations", [[]])
                if gens and gens[0]:
                    text = gens[0][0].get("text", "")
                    if text:
                        return text
        except (json.JSONDecodeError, TypeError):
            pass

        return ""


# ============================================================================
#  Cross-Layer Correlator
# ============================================================================

class CrossLayerCorrelator:
    """
    Correlates Knowledge Graph contradictions (Layer 1) with
    the communication graph topology (Layer 3).

    Identifies when poor coordination (redundant paths, communication loops)
    in the agent flow directly causes factual inconsistencies in the artifacts.
    """

    def correlate(
        self,
        knowledge_graph: ArtifactKnowledgeGraph,
        communication_graph: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Correlate KG contradictions with communication topology.

        Args:
            knowledge_graph: The artifact KG with extracted triplets
            communication_graph: Layer 3 graph from trace
                (with edges, adjacency_list, etc.)

        Returns:
            Correlation report dict
        """
        contradictions = knowledge_graph.find_contradictions(
            mode=getattr(config, "KG_CONTRADICTION_MODE", "semantic")
        )

        # Map agent names to their position in the communication graph
        adjacency = communication_graph.get("adjacency_list", {})
        comm_edges = communication_graph.get("edges", [])

        # Build reverse map: which comm edges connect the agents in each conflict
        correlations = []
        for conflict in contradictions:
            # Find if there's a communication edge between the two conflicting agents
            related_edges = []
            for edge in comm_edges:
                src = edge.get("source", "")
                tgt = edge.get("target", "")
                if (src == conflict.agent_a and tgt == conflict.agent_b) or \
                   (src == conflict.agent_b and tgt == conflict.agent_a):
                    related_edges.append(edge)

            # Also check if they share a path (indirect communication)
            shared_path = self._find_shared_path(
                conflict.agent_a, conflict.agent_b, adjacency
            )

            correlations.append({
                "conflict": asdict(conflict),
                "direct_communication": len(related_edges) > 0,
                "communication_edges": related_edges,
                "shared_path": shared_path,
                "diagnosis": self._diagnose(conflict, related_edges, shared_path),
            })

        # Compute summary metrics
        total_conflicts = len(contradictions)
        comm_linked = sum(1 for c in correlations if c["direct_communication"])
        path_linked = sum(1 for c in correlations if c["shared_path"])

        return {
            "correlations": correlations,
            "summary": {
                "total_contradictions": total_conflicts,
                "communication_linked": comm_linked,
                "path_linked": path_linked,
                "isolated_contradictions": total_conflicts - path_linked,
                "coordination_fault_ratio": (
                    comm_linked / total_conflicts if total_conflicts > 0 else 0.0
                ),
            },
        }

    @staticmethod
    def _find_shared_path(
        agent_a: str, agent_b: str,
        adjacency: Dict[str, List[str]]
    ) -> Optional[List[str]]:
        """BFS to find a path between two agents in the communication graph."""
        if agent_a == agent_b:
            return [agent_a]

        visited = {agent_a}
        queue = [[agent_a]]

        while queue:
            path = queue.pop(0)
            current = path[-1]

            for neighbor in adjacency.get(current, []):
                if neighbor == agent_b:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])

        return None

    @staticmethod
    def _diagnose(
        conflict: ConsistencyConflict,
        related_edges: List[Dict],
        shared_path: Optional[List[str]]
    ) -> str:
        """Generate a human-readable diagnosis for a correlation."""
        if conflict.agent_a == conflict.agent_b:
            return (
                f"Self-contradiction: {conflict.agent_a} asserted both "
                f"'{conflict.value_a}' and '{conflict.value_b}' for "
                f"({conflict.subject}, {conflict.predicate})"
            )

        if related_edges:
            return (
                f"Direct coordination fault: {conflict.agent_a} → {conflict.agent_b} "
                f"disagree on ({conflict.subject}, {conflict.predicate}). "
                f"Values: '{conflict.value_a}' vs '{conflict.value_b}'"
            )

        if shared_path:
            path_str = " → ".join(shared_path)
            return (
                f"Indirect propagation: {conflict.agent_a} and {conflict.agent_b} "
                f"connected via [{path_str}] disagree on "
                f"({conflict.subject}, {conflict.predicate})"
            )

        return (
            f"Isolated contradiction between {conflict.agent_a} and "
            f"{conflict.agent_b} on ({conflict.subject}, {conflict.predicate})"
        )


# ============================================================================
#  Diagnostic Rules Engine
# ============================================================================

class DiagnosticEngine:
    """
    Formal diagnostic rules engine for the Knowledge Graph.

    Implements 3 rules that detect specific types of factual errors
    in multi-agent systems:
      - Rule L1L2: Agent misinterprets a tool's output
      - Rule L3:   Cascading hallucination across agents
      - Rule Self: Same agent contradicts itself

    Each rule produces a Diagnostic object with structured metadata
    for downstream analysis and reporting.
    """

    def run_diagnostics(
        self, kg: ArtifactKnowledgeGraph
    ) -> List[Diagnostic]:
        """
        Run all diagnostic rules on the knowledge graph.

        Args:
            kg: Fully populated ArtifactKnowledgeGraph

        Returns:
            List of Diagnostic findings
        """
        diagnostics = []

        # Get contradictions using semantic mode
        mode = getattr(config, "KG_CONTRADICTION_MODE", "semantic")
        contradictions = kg.find_contradictions(mode=mode)

        for conflict in contradictions:
            if conflict.conflict_type == "tool_agent_mismatch":
                diagnostics.append(self._rule_l1l2(conflict, kg))
            elif conflict.conflict_type == "inter_agent_mismatch":
                diagnostics.append(self._rule_l3(conflict, kg))
            elif conflict.conflict_type == "self_contradiction":
                diagnostics.append(self._rule_self(conflict, kg))
            # state_change is not an error, skip

        return diagnostics

    @staticmethod
    def _rule_l1l2(
        conflict: ConsistencyConflict,
        kg: ArtifactKnowledgeGraph,
    ) -> Diagnostic:
        """
        Rule L1L2: Layer 1/Layer 2 Misinterpretation.

        Fires when a Subject has two identical Predicate edges from
        [T] (Tool) and [A] (Agent) sources pointing to semantically
        different Object nodes.
        """
        # Identify which triplet is tool-sourced vs agent-sourced
        ta = kg.triplets[conflict.triplet_a_id - 1] if conflict.triplet_a_id <= len(kg.triplets) else None
        tb = kg.triplets[conflict.triplet_b_id - 1] if conflict.triplet_b_id <= len(kg.triplets) else None

        if ta and tb:
            tool_val = ta.object if ta.source_type == "tool" else tb.object
            agent_val = ta.object if ta.source_type == "agent" else tb.object
            agent_name = ta.agent_id if ta.source_type == "agent" else tb.agent_id
        else:
            tool_val = conflict.value_a
            agent_val = conflict.value_b
            agent_name = conflict.agent_a

        return Diagnostic(
            rule_id="L1L2_MISINTERPRETATION",
            severity="critical",
            description=(
                f"Agent '{agent_name}' misinterpreted tool output for "
                f"({conflict.subject}, {conflict.predicate}). "
                f"Tool reported '{tool_val}' but agent claimed '{agent_val}'."
            ),
            involved_agents=[conflict.agent_a, conflict.agent_b],
            involved_triplet_ids=[conflict.triplet_a_id, conflict.triplet_b_id],
            subject=conflict.subject,
            predicate=conflict.predicate,
            value_expected=tool_val,
            value_claimed=agent_val,
        )

    @staticmethod
    def _rule_l3(
        conflict: ConsistencyConflict,
        kg: ArtifactKnowledgeGraph,
    ) -> Diagnostic:
        """
        Rule L3: Cascading Hallucination.

        Fires when Agent A and Agent B report different values for the
        same (subject, predicate), indicating a fact was corrupted as it
        propagated through the multi-agent system.
        """
        # The earlier step is the "source of truth" (closer to tool output)
        if conflict.step_a <= conflict.step_b:
            origin_agent = conflict.agent_a
            cascade_agent = conflict.agent_b
            origin_val = conflict.value_a
            cascade_val = conflict.value_b
        else:
            origin_agent = conflict.agent_b
            cascade_agent = conflict.agent_a
            origin_val = conflict.value_b
            cascade_val = conflict.value_a

        return Diagnostic(
            rule_id="L3_CASCADING_HALLUCINATION",
            severity="high",
            description=(
                f"Cascading hallucination: '{cascade_agent}' reports "
                f"'{cascade_val}' for ({conflict.subject}, {conflict.predicate}) "
                f"but '{origin_agent}' (step {min(conflict.step_a, conflict.step_b)}) "
                f"established '{origin_val}'."
            ),
            involved_agents=[origin_agent, cascade_agent],
            involved_triplet_ids=[conflict.triplet_a_id, conflict.triplet_b_id],
            subject=conflict.subject,
            predicate=conflict.predicate,
            value_expected=origin_val,
            value_claimed=cascade_val,
        )

    @staticmethod
    def _rule_self(
        conflict: ConsistencyConflict,
        kg: ArtifactKnowledgeGraph,
    ) -> Diagnostic:
        """
        Rule Self: Self-Contradiction.

        Fires when the same agent asserts contradictory values for the
        same (subject, predicate) at the same or similar step.
        """
        return Diagnostic(
            rule_id="SELF_CONTRADICTION",
            severity="high",
            description=(
                f"Self-contradiction: '{conflict.agent_a}' asserted both "
                f"'{conflict.value_a}' and '{conflict.value_b}' for "
                f"({conflict.subject}, {conflict.predicate})."
            ),
            involved_agents=[conflict.agent_a],
            involved_triplet_ids=[conflict.triplet_a_id, conflict.triplet_b_id],
            subject=conflict.subject,
            predicate=conflict.predicate,
            value_expected=conflict.value_a,
            value_claimed=conflict.value_b,
        )


# ============================================================================
#  Knowledge Graph Visualization
# ============================================================================

def visualize_knowledge_graph(
    kg_report: Dict[str, Any],
    output_path: str = None,
) -> Optional[str]:
    """
    Render the Artifact Knowledge Graph as a professional network diagram.

    Creates a visually rich graph showing:
    - Entity nodes (hexagonal) vs value nodes (circular), colored by introducing agent
    - Edges colored by agent with source type annotations (tool/agent)
    - Edge labels showing predicates
    - Contradiction highlights
    - Stats panel with provenance breakdown, fact trails, cross-layer summary
    - Subtitle with trace file info

    Args:
        kg_report: The full KG report dict (from build_knowledge_graph)
        output_path: Where to save the image (.png). If None, auto-generates path.

    Returns:
        Path to the saved image, or None if visualization failed
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.lines import Line2D
        import networkx as nx
    except ImportError:
        print("  [WARN] matplotlib and/or networkx not installed. Skipping KG visualization.")
        print("  Install with: pip install matplotlib networkx")
        return None

    kg_data = kg_report.get("knowledge_graph", {})
    nodes = kg_data.get("nodes", {})
    edges = kg_data.get("edges", [])
    triplets = kg_data.get("triplets", [])
    contradictions = kg_data.get("contradictions", [])
    summary = kg_data.get("summary", {})
    provenance = kg_report.get("provenance", {})
    cross_layer = kg_report.get("cross_layer_correlation", {}).get("summary", {})

    if not nodes:
        print("  [WARN] No nodes in KG, skipping visualization.")
        return None

    # ── Build NetworkX Graph ──
    G = nx.MultiDiGraph()

    for node_id, meta in nodes.items():
        G.add_node(node_id, **meta)

    for edge in edges:
        G.add_edge(
            edge["source"], edge["target"],
            predicate=edge.get("predicate", ""),
            agent_id=edge.get("agent_id", "unknown"),
            source_type=edge.get("source_type", ""),
            confidence=edge.get("confidence", 1.0),
            triplet_id=edge.get("triplet_id", 0),
        )

    # ── Color Palette ──
    AGENT_COLORS = [
        "#2196F3",  # Blue
        "#FF5722",  # Deep Orange
        "#4CAF50",  # Green
        "#9C27B0",  # Purple
        "#FF9800",  # Amber
        "#00BCD4",  # Cyan
        "#E91E63",  # Pink
        "#607D8B",  # Blue Grey
    ]
    ENTITY_BASE = "#1E88E5"        # Base blue for entity nodes
    VALUE_BASE = "#78909C"         # Base grey for value nodes
    CONTRADICTION_COLOR = "#F44336"
    BG_COLOR = "#0D1117"
    TEXT_COLOR = "#E6EDF3"
    PANEL_BG = "#161B22"
    GRID_COLOR = "#21262D"
    ACCENT = "#58A6FF"             # Highlight accent

    # Map agents to colors
    agents_involved = summary.get("agents_involved", [])
    agent_color_map = {}
    for i, agent in enumerate(agents_involved):
        agent_color_map[agent] = AGENT_COLORS[i % len(AGENT_COLORS)]

    # ── Figure Setup ──
    fig = plt.figure(figsize=(24, 16), facecolor=BG_COLOR, dpi=150)

    # Layout: graph (left 65%) + stats panel (right 35%)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.02)
    ax_graph = fig.add_subplot(gs[0, 0])
    ax_stats = fig.add_subplot(gs[0, 1])

    ax_graph.set_facecolor(BG_COLOR)
    ax_stats.set_facecolor(PANEL_BG)

    # ── Layout ──
    if len(G.nodes) <= 25:
        pos = nx.spring_layout(G, k=2.8, iterations=100, seed=42)
    else:
        pos = nx.kamada_kawai_layout(G)

    # ── Node Colors by Introducing Agent ──
    node_colors_entity = []
    node_colors_value = []
    entity_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "entity"]
    value_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "value"]

    for n in entity_nodes:
        first_by = G.nodes[n].get("first_seen_by", "unknown")
        node_colors_entity.append(agent_color_map.get(first_by, ENTITY_BASE))
    for n in value_nodes:
        first_by = G.nodes[n].get("first_seen_by", "unknown")
        node_colors_value.append(agent_color_map.get(first_by, VALUE_BASE))

    # Entity nodes (larger, hexagonal)
    if entity_nodes:
        nx.draw_networkx_nodes(
            G, pos, nodelist=entity_nodes, ax=ax_graph,
            node_color=node_colors_entity, node_size=2200,
            node_shape="h", edgecolors="#90CAF9", linewidths=2.5, alpha=0.95
        )

    # Value nodes (smaller, circular)
    if value_nodes:
        nx.draw_networkx_nodes(
            G, pos, nodelist=value_nodes, ax=ax_graph,
            node_color=node_colors_value, node_size=1400,
            node_shape="o", edgecolors="#B0BEC5", linewidths=1.5, alpha=0.85
        )

    # ── Draw Edges by Agent ──
    for agent_id, color in agent_color_map.items():
        agent_edges = [
            (e["source"], e["target"]) for e in edges
            if e.get("agent_id") == agent_id
        ]
        if agent_edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=agent_edges, ax=ax_graph,
                edge_color=color, width=2.0,
                alpha=0.75, arrows=True,
                arrowsize=18, arrowstyle="-|>",
                connectionstyle="arc3,rad=0.1",
                min_source_margin=25, min_target_margin=20,
            )

    # ── Edge Labels: predicate + source type ──
    edge_labels = {}
    for e in edges:
        key = (e["source"], e["target"])
        pred = e.get("predicate", "").rstrip(":")
        stype = e.get("source_type", "")
        label_str = f"{pred}"
        if stype:
            label_str += f" [{stype[0].upper()}]"  # [T] for tool, [A] for agent
        if key in edge_labels:
            edge_labels[key] += f"\n{label_str}"
        else:
            edge_labels[key] = label_str

    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, ax=ax_graph,
        font_size=6.5, font_color="#B0BEC5",
        bbox=dict(boxstyle="round,pad=0.15", facecolor=BG_COLOR,
                  edgecolor="none", alpha=0.8),
        rotate=True,
    )

    # ── Node Labels with agent annotation ──
    node_labels = {}
    for n, d in G.nodes(data=True):
        label = d.get("label", n)
        if len(label) > 18:
            label = label[:15] + "..."
        mentioned = d.get("mentioned_by", [])
        if isinstance(mentioned, set):
            mentioned = list(mentioned)
        if len(mentioned) > 1:
            label += f"\n({len(mentioned)} agents)"
        node_labels[n] = label

    nx.draw_networkx_labels(
        G, pos, labels=node_labels, ax=ax_graph,
        font_size=7, font_color="white", font_weight="bold",
        font_family="sans-serif",
    )

    # ── Title + Subtitle ──
    trace_file = kg_report.get("trace_file", "")
    ax_graph.set_title(
        "Artifact Knowledge Graph\n",
        fontsize=22, fontweight="bold", color=TEXT_COLOR,
        pad=15, fontfamily="sans-serif",
    )
    ax_graph.text(
        0.5, 1.02, f"[T]=Tool fact  [A]=Agent claim  |  Source: {os.path.basename(trace_file)}",
        transform=ax_graph.transAxes, fontsize=9, color="#8B949E",
        ha="center", va="bottom", fontfamily="sans-serif",
    )

    ax_graph.axis("off")

    # ══════════════════════════════════════════════
    #   RIGHT PANEL: Stats, Provenance, Trails
    # ══════════════════════════════════════════════
    ax_stats.axis("off")

    # ── Panel Title ──
    ax_stats.text(
        0.5, 0.97, "Knowledge Graph Report",
        transform=ax_stats.transAxes, fontsize=16,
        fontweight="bold", color=ACCENT,
        ha="center", va="top", fontfamily="sans-serif",
    )

    # ── Section 1: Graph Statistics ──
    y_pos = 0.91
    ax_stats.text(
        0.5, y_pos, "Graph Statistics",
        transform=ax_stats.transAxes, fontsize=12,
        fontweight="bold", color=TEXT_COLOR,
        ha="center", va="top", fontfamily="sans-serif",
    )
    y_pos -= 0.04

    stats_lines = [
        ("Total Triplets", str(summary.get("total_triplets", 0))),
        ("Nodes (entities)", str(summary.get("total_nodes", 0))),
        ("Edges (relations)", str(summary.get("total_edges", 0))),
        ("Tool Facts", str(summary.get("tool_triplets", 0))),
        ("Agent Claims", str(summary.get("agent_triplets", 0))),
        ("Contradictions", str(summary.get("total_contradictions", 0))),
    ]

    for label, value in stats_lines:
        ax_stats.text(
            0.08, y_pos, label,
            transform=ax_stats.transAxes, fontsize=9.5,
            color="#8B949E", ha="left", va="top", fontfamily="sans-serif",
        )
        color = CONTRADICTION_COLOR if label == "Contradictions" and int(value) > 0 else TEXT_COLOR
        ax_stats.text(
            0.92, y_pos, value,
            transform=ax_stats.transAxes, fontsize=9.5,
            color=color, ha="right", va="top",
            fontweight="bold", fontfamily="sans-serif",
        )
        y_pos -= 0.035

    # Separator
    y_pos -= 0.01
    ax_stats.plot([0.05, 0.95], [y_pos, y_pos],
                  color=GRID_COLOR, linewidth=0.8,
                  transform=ax_stats.transAxes, clip_on=False)
    y_pos -= 0.025

    # ── Section 2: Agent Provenance Breakdown ──
    ax_stats.text(
        0.5, y_pos, "Agent Provenance",
        transform=ax_stats.transAxes, fontsize=12,
        fontweight="bold", color=TEXT_COLOR,
        ha="center", va="top", fontfamily="sans-serif",
    )
    y_pos -= 0.04

    for agent_id, color in agent_color_map.items():
        display_name = agent_id.replace("_", " ").title()
        agent_facts = provenance.get(agent_id, [])
        tool_count = sum(1 for t in agent_facts if t.get("source_type") == "tool")
        agent_count = sum(1 for t in agent_facts if t.get("source_type") == "agent")

        # Color dot + name
        ax_stats.plot(
            0.08, y_pos, marker="o", markersize=9,
            color=color, transform=ax_stats.transAxes,
        )
        ax_stats.text(
            0.14, y_pos, display_name,
            transform=ax_stats.transAxes, fontsize=9.5,
            color=TEXT_COLOR, ha="left", va="center", fontfamily="sans-serif",
        )
        # Fact count breakdown
        count_str = f"{len(agent_facts)} facts"
        if tool_count and agent_count:
            count_str = f"{tool_count}T + {agent_count}A"
        elif tool_count:
            count_str = f"{tool_count} tool"
        elif agent_count:
            count_str = f"{agent_count} agent"
        ax_stats.text(
            0.92, y_pos, count_str,
            transform=ax_stats.transAxes, fontsize=9,
            color=color, ha="right", va="center",
            fontweight="bold", fontfamily="sans-serif",
        )
        y_pos -= 0.035

    # Separator
    y_pos -= 0.01
    ax_stats.plot([0.05, 0.95], [y_pos, y_pos],
                  color=GRID_COLOR, linewidth=0.8,
                  transform=ax_stats.transAxes, clip_on=False)
    y_pos -= 0.025

    # ── Section 3: Node Types Legend ──
    ax_stats.text(
        0.5, y_pos, "Node Types",
        transform=ax_stats.transAxes, fontsize=12,
        fontweight="bold", color=TEXT_COLOR,
        ha="center", va="top", fontfamily="sans-serif",
    )
    y_pos -= 0.04

    ax_stats.plot(0.08, y_pos, marker="H", markersize=11,
                  color=ENTITY_BASE, markeredgecolor="#90CAF9",
                  markeredgewidth=1.5, transform=ax_stats.transAxes)
    ax_stats.text(0.14, y_pos, f"Entity / Subject ({len(entity_nodes)})",
                  transform=ax_stats.transAxes, fontsize=9.5,
                  color=TEXT_COLOR, ha="left", va="center", fontfamily="sans-serif")
    y_pos -= 0.035

    ax_stats.plot(0.08, y_pos, marker="o", markersize=9,
                  color=VALUE_BASE, markeredgecolor="#B0BEC5",
                  markeredgewidth=1.5, transform=ax_stats.transAxes)
    ax_stats.text(0.14, y_pos, f"Value / Object ({len(value_nodes)})",
                  transform=ax_stats.transAxes, fontsize=9.5,
                  color=TEXT_COLOR, ha="left", va="center", fontfamily="sans-serif")
    y_pos -= 0.04

    # Separator
    ax_stats.plot([0.05, 0.95], [y_pos, y_pos],
                  color=GRID_COLOR, linewidth=0.8,
                  transform=ax_stats.transAxes, clip_on=False)
    y_pos -= 0.025

    # ── Section 4: Sample Fact Trails ──
    ax_stats.text(
        0.5, y_pos, "Fact Trails (sample)",
        transform=ax_stats.transAxes, fontsize=12,
        fontweight="bold", color=TEXT_COLOR,
        ha="center", va="top", fontfamily="sans-serif",
    )
    y_pos -= 0.035

    shown = 0
    for t in triplets[:8]:  # Show up to 8 sample facts
        subj = t.get("subject", "?")[:15]
        pred = t.get("predicate", "?")[:15]
        obj = t.get("object", "?")[:18]
        stype = "T" if t.get("source_type") == "tool" else "A"
        conf = t.get("confidence", 1.0)

        trail = f"[{stype}] {subj} → {pred} → {obj}"
        color = "#58A6FF" if stype == "T" else "#8B949E"
        ax_stats.text(
            0.05, y_pos, trail,
            transform=ax_stats.transAxes, fontsize=7.5,
            color=color, ha="left", va="top",
            fontfamily="monospace",
        )
        # Confidence bar (small)
        bar_x = 0.82
        bar_w = 0.12 * conf
        ax_stats.plot(
            [bar_x, bar_x + bar_w], [y_pos - 0.003, y_pos - 0.003],
            color=color, linewidth=3, alpha=0.6,
            transform=ax_stats.transAxes, clip_on=False, solid_capstyle="round",
        )
        y_pos -= 0.028
        shown += 1

    if len(triplets) > 8:
        ax_stats.text(
            0.5, y_pos, f"... +{len(triplets) - 8} more facts",
            transform=ax_stats.transAxes, fontsize=8,
            color="#484F58", ha="center", va="top", fontfamily="sans-serif",
        )
        y_pos -= 0.025

    # ── Section 5: Contradictions ──
    if contradictions:
        y_pos -= 0.01
        ax_stats.plot([0.05, 0.95], [y_pos, y_pos],
                      color=CONTRADICTION_COLOR, linewidth=0.8,
                      transform=ax_stats.transAxes, clip_on=False)
        y_pos -= 0.025
        ax_stats.text(
            0.5, y_pos, f"Contradictions ({len(contradictions)})",
            transform=ax_stats.transAxes, fontsize=12,
            fontweight="bold", color=CONTRADICTION_COLOR,
            ha="center", va="top", fontfamily="sans-serif",
        )
        y_pos -= 0.04
        for c in contradictions[:3]:
            ax_stats.text(
                0.05, y_pos,
                f"({c['subject'][:15]}, {c['predicate'][:15]})",
                transform=ax_stats.transAxes, fontsize=8,
                color="#F48FB1", ha="left", va="top", fontfamily="sans-serif",
            )
            y_pos -= 0.028
            ax_stats.text(
                0.08, y_pos,
                f"{c['agent_a']}: \"{c['value_a'][:20]}\"",
                transform=ax_stats.transAxes, fontsize=7,
                color="#EF9A9A", ha="left", va="top", fontfamily="sans-serif",
            )
            y_pos -= 0.025
            ax_stats.text(
                0.08, y_pos,
                f"{c['agent_b']}: \"{c['value_b'][:20]}\"",
                transform=ax_stats.transAxes, fontsize=7,
                color="#EF9A9A", ha="left", va="top", fontfamily="sans-serif",
            )
            y_pos -= 0.03

    # ── Section 6: Cross-Layer Correlation ──
    if cross_layer and cross_layer.get("total_contradictions", 0) > 0:
        y_pos -= 0.01
        ax_stats.plot([0.05, 0.95], [y_pos, y_pos],
                      color=GRID_COLOR, linewidth=0.8,
                      transform=ax_stats.transAxes, clip_on=False)
        y_pos -= 0.025
        ax_stats.text(
            0.5, y_pos, "Cross-Layer Correlation",
            transform=ax_stats.transAxes, fontsize=12,
            fontweight="bold", color=TEXT_COLOR,
            ha="center", va="top", fontfamily="sans-serif",
        )
        y_pos -= 0.035
        for label, key in [
            ("Comm-linked", "communication_linked"),
            ("Path-linked", "path_linked"),
            ("Coord. fault ratio", "coordination_fault_ratio"),
        ]:
            val = cross_layer.get(key, 0)
            val_str = f"{val:.0%}" if isinstance(val, float) else str(val)
            ax_stats.text(0.08, y_pos, label,
                          transform=ax_stats.transAxes, fontsize=9,
                          color="#8B949E", ha="left", va="top", fontfamily="sans-serif")
            ax_stats.text(0.92, y_pos, val_str,
                          transform=ax_stats.transAxes, fontsize=9,
                          color=TEXT_COLOR, ha="right", va="top",
                          fontweight="bold", fontfamily="sans-serif")
            y_pos -= 0.03

    # ── Timestamp + branding ──
    generated_at = kg_report.get("generated_at", "")
    fig.text(
        0.01, 0.01,
        f"MASEF Knowledge Graph  |  Generated: {generated_at}",
        fontsize=8, color="#484F58", fontfamily="sans-serif",
    )

    # ── Panel border ──
    for spine in ax_stats.spines.values():
        spine.set_edgecolor(GRID_COLOR)
        spine.set_linewidth(1)
        spine.set_visible(True)

    plt.tight_layout()

    # ── Save ──
    if not output_path:
        output_dir = getattr(config, "DEFAULT_OUTPUT_DIR", "evaluation_output")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"knowledge_graph_{timestamp}.png")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(
        output_path, dpi=150,
        facecolor=BG_COLOR, edgecolor="none",
        bbox_inches="tight", pad_inches=0.3,
    )
    plt.close(fig)

    print(f"  Saved KG visualization: {output_path}")
    return output_path


# ============================================================================
#  Pipeline Entry Point
# ============================================================================

def build_knowledge_graph(
    trace_file: str,
    output_path: str = None
) -> Dict[str, Any]:
    """
    Main entry point: build KG from trace file and optionally save to disk.

    Args:
        trace_file: Path to trace JSON
        output_path: Optional path for output JSON

    Returns:
        Complete KG report dict
    """
    print(f"\n  Loading trace: {trace_file}")

    with open(trace_file, "r", encoding="utf-8") as f:
        trace_data = json.load(f)

    # Build KG
    builder = KnowledgeGraphBuilder()
    kg = builder.build_from_trace(trace_data)

    print(f"  Extracted {len(kg.triplets)} triplets across {len(kg.nodes)} entities")

    # Cross-layer correlation
    comm_graph = trace_data.get("communication_graph", {})
    correlator = CrossLayerCorrelator()
    correlation_report = correlator.correlate(kg, comm_graph)

    # Run diagnostics engine
    diag_engine = DiagnosticEngine()
    diagnostics = diag_engine.run_diagnostics(kg)
    if diagnostics:
        print(f"  Diagnostics: {len(diagnostics)} findings")
        for d in diagnostics:
            print(f"    [{d.rule_id}] {d.severity.upper()}: {d.description[:80]}")
    else:
        print(f"  Diagnostics: 0 findings (no errors detected)")

    # Compose full report
    kg_dict = kg.to_dict()
    report = {
        "generated_at": datetime.now().isoformat(),
        "trace_file": trace_file,
        "knowledge_graph": kg_dict,
        "cross_layer_correlation": correlation_report,
        "diagnostics": [asdict(d) for d in diagnostics],
        "provenance": {
            agent_id: [asdict(t) for t in kg.get_triplets_by_agent(agent_id)]
            for agent_id in kg_dict["summary"]["agents_involved"]
        },
    }

    # Save JSON if path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        print(f"  Saved KG to: {output_path}")

    # Auto-generate visualization
    img_path = None
    if output_path:
        img_path = output_path.replace(".json", ".png")
    viz_result = visualize_knowledge_graph(report, output_path=img_path)
    if viz_result:
        report["visualization_path"] = viz_result

    return report


def print_kg_report(report: Dict[str, Any]):
    """Print a human-readable KG summary."""
    kg_summary = report.get("knowledge_graph", {}).get("summary", {})
    corr_summary = report.get("cross_layer_correlation", {}).get("summary", {})

    print("\n  +---------------------------------------+")
    print("  |   ARTIFACT KNOWLEDGE GRAPH REPORT     |")
    print("  +---------------------------------------+")
    print(f"  Nodes (entities):      {kg_summary.get('total_nodes', 0)}")
    print(f"  Edges (relations):     {kg_summary.get('total_edges', 0)}")
    print(f"  Triplets extracted:    {kg_summary.get('total_triplets', 0)}")
    print(f"    +-- From tools:      {kg_summary.get('tool_triplets', 0)}")
    print(f"    +-- From agents:     {kg_summary.get('agent_triplets', 0)}")
    print(f"  Agents involved:       {', '.join(kg_summary.get('agents_involved', []))}")
    print(f"  Contradictions found:  {kg_summary.get('total_contradictions', 0)}")

    if corr_summary:
        print(f"\n  Cross-Layer Correlation:")
        print(f"    Communication-linked: {corr_summary.get('communication_linked', 0)}")
        print(f"    Path-linked:          {corr_summary.get('path_linked', 0)}")
        print(f"    Coordination fault:   {corr_summary.get('coordination_fault_ratio', 0):.1%}")

    # Visualization path
    viz_path = report.get("visualization_path")
    if viz_path:
        print(f"\n  Visualization saved:   {viz_path}")

    # Print contradictions detail
    contradictions = report.get("knowledge_graph", {}).get("contradictions", [])
    if contradictions:
        print(f"\n  Contradiction Details:")
        for c in contradictions[:5]:  # Show at most 5
            print(f"    [{c['severity'].upper()}] ({c['subject']}, {c['predicate']})")
            print(f"      Agent {c['agent_a']}: \"{c['value_a']}\"")
            print(f"      Agent {c['agent_b']}: \"{c['value_b']}\"")

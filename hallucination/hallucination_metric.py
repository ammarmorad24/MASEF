"""
Hallucination Metric Module

Uses embeddings to:
1. Exclude redundant facts (semantic deduplication)
2. Cluster facts by topic
3. Track fact sequence and flow
4. Calculate groundedness scores

"""

import json
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
from collections import defaultdict

# Lazy imports for optional dependencies
_sentence_transformer = None
_sklearn_cluster = None
_sklearn_metrics = None


def _get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """Lazy load the sentence transformer model."""
    global _sentence_transformer
    if _sentence_transformer is None:
        from sentence_transformers import SentenceTransformer
        _sentence_transformer = SentenceTransformer(model_name)
    return _sentence_transformer


def _get_clustering():
    """Lazy load sklearn clustering."""
    global _sklearn_cluster
    if _sklearn_cluster is None:
        from sklearn import cluster as _sklearn_cluster
    return _sklearn_cluster


def _get_metrics():
    """Lazy load sklearn metrics."""
    global _sklearn_metrics
    if _sklearn_metrics is None:
        from sklearn import metrics as _sklearn_metrics
    return _sklearn_metrics


@dataclass
class FactWithEmbedding:
    """A fact with its embedding and metadata."""
    fact_id: int
    claim: str
    source: str
    source_type: str  # 'tool', 'agent', or 'expectation'
    span_id: str
    embedding: np.ndarray = field(default=None, repr=False)
    cluster_id: int = -1
    sequence_index: int = -1
    timestamp: float = 0.0  # When this fact was generated
    is_redundant: bool = False
    groundedness_score: float = 0.0
    grounded_by: List[int] = field(default_factory=list)  # IDs of supporting tool facts
    # Expectation-specific fields
    verified: Optional[bool] = None
    violated_by: Optional[List[int]] = None
    # Classification fields (populated during analysis)
    classification: str = ''  # 'grounded', 'hallucination', 'incorrect_transformation', 'downstream_propagation'
    classification_reason: str = ''


@dataclass
class GroundednessResult:
    """Result of groundedness analysis."""
    overall_score: float
    grounded_facts: int
    ungrounded_facts: int
    partially_grounded_facts: int
    creative_reasoning_facts: int  # Facts in the "creativity zone"
    total_agent_facts: int
    fact_scores: List[Dict[str, Any]]


@dataclass
class ClusterInfo:
    """Information about a fact cluster/topic."""
    cluster_id: int
    topic_summary: str
    fact_ids: List[int]
    centroid: np.ndarray = field(default=None, repr=False)
    tool_facts_count: int = 0
    agent_facts_count: int = 0


class HallucinationMetric:
    """
    Comprehensive hallucination detection using embeddings.
    
    Features:
    - Semantic deduplication of facts
    - Topic clustering
    - Sequence tracking
    - Groundedness scoring
    """
    
    def __init__(self, 
                 embedding_model: str = "all-MiniLM-L6-v2",
                 similarity_threshold: float = 0.85,
                 groundedness_threshold: float = 0.85,
                 creative_threshold: float = 0.65,
                 n_clusters: int = None,
                 use_timestamp_filter: bool = True):
        """
        Initialize the metric calculator.
        
        Args:
            embedding_model: Sentence transformer model name
            similarity_threshold: Threshold for considering facts as duplicates (0-1)
            groundedness_threshold: Minimum similarity to consider a fact fully grounded (0-1)
            creative_threshold: Minimum similarity for "creative reasoning" zone (0-1)
            n_clusters: Number of topic clusters (None for auto-detection)
            use_timestamp_filter: Whether to use timestamp for temporal causality filtering
        """
        self.embedding_model_name = embedding_model
        self.similarity_threshold = similarity_threshold
        self.groundedness_threshold = groundedness_threshold
        self.creative_threshold = creative_threshold
        self.n_clusters = n_clusters
        self.use_timestamp_filter = use_timestamp_filter
        self._model = None
        
    @property
    def model(self):
        """Lazy load embedding model."""
        if self._model is None:
            self._model = _get_embedding_model(self.embedding_model_name)
        return self._model
    
    def load_fact_table(self, file_path: str) -> Dict[str, Any]:
        """Load a fact table from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def embed_facts(self, facts: List[Dict]) -> List[FactWithEmbedding]:
        """Generate embeddings for all facts."""
        claims = [f['claim'] for f in facts]
        embeddings = self.model.encode(claims, convert_to_numpy=True, show_progress_bar=True)
        
        facts_with_embeddings = []
        for i, fact in enumerate(facts):
            facts_with_embeddings.append(FactWithEmbedding(
                fact_id=fact['fact_id'],
                claim=fact['claim'],
                source=fact['source'],
                source_type=fact['source_type'],
                span_id=fact['span_id'],
                embedding=embeddings[i],
                sequence_index=fact.get('sequence_index', i),
                timestamp=fact.get('timestamp', 0.0),
                # Expectation-specific fields
                verified=fact.get('verified'),
                violated_by=fact.get('violated_by')
            ))
        
        return facts_with_embeddings
    
    def compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity matrix for embeddings."""
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-10)
        # Compute similarity
        return np.dot(normalized, normalized.T)
    
    def deduplicate_facts(self, facts: List[FactWithEmbedding]) -> List[FactWithEmbedding]:
        """
        Remove redundant facts using semantic similarity.
        Keeps the first occurrence and marks others as redundant.
        """
        if not facts:
            return facts
            
        embeddings = np.array([f.embedding for f in facts])
        similarity_matrix = self.compute_similarity_matrix(embeddings)
        
        # Mark redundant facts (keeping first occurrence)
        seen = set()
        for i, fact in enumerate(facts):
            if i in seen:
                continue
            # Find all similar facts
            similar_indices = np.where(similarity_matrix[i] >= self.similarity_threshold)[0]
            for j in similar_indices:
                if j != i and j not in seen:
                    facts[j].is_redundant = True
                    seen.add(j)
        
        return facts
    
    def deduplicate_by_source_type(self, facts: List[FactWithEmbedding]) -> Tuple[List[FactWithEmbedding], List[FactWithEmbedding], List[FactWithEmbedding]]:
        """
        Deduplicate facts separately for each source type.
        Returns (tool_facts, agent_facts, expectation_facts) with redundancy marked.
        """
        tool_facts = [f for f in facts if f.source_type == 'tool']
        agent_facts = [f for f in facts if f.source_type == 'agent']
        expectation_facts = [f for f in facts if f.source_type == 'expectation']
        
        tool_facts = self.deduplicate_facts(tool_facts)
        agent_facts = self.deduplicate_facts(agent_facts)
        # Expectation facts are not deduplicated - each constraint is unique
        
        return tool_facts, agent_facts, expectation_facts
    
    def cluster_facts(self, facts: List[FactWithEmbedding], 
                     n_clusters: int = None) -> Tuple[List[FactWithEmbedding], List[ClusterInfo]]:
        """
        Cluster facts by topic using embeddings.
        
        Args:
            facts: List of facts with embeddings
            n_clusters: Number of clusters (auto-detect if None)
            
        Returns:
            (facts with cluster assignments, cluster info list)
        """
        if not facts:
            return facts, []
        
        # Filter out redundant facts for clustering
        active_facts = [f for f in facts if not f.is_redundant]
        if len(active_facts) < 2:
            for f in active_facts:
                f.cluster_id = 0
            return facts, [ClusterInfo(
                cluster_id=0,
                topic_summary="All facts",
                fact_ids=[f.fact_id for f in active_facts],
                tool_facts_count=sum(1 for f in active_facts if f.source_type == 'tool'),
                agent_facts_count=sum(1 for f in active_facts if f.source_type == 'agent')
            )]
        
        embeddings = np.array([f.embedding for f in active_facts])
        
        # Auto-detect number of clusters if not specified
        if n_clusters is None:
            n_clusters = self.n_clusters or min(max(2, len(active_facts) // 5), 10)
        
        n_clusters = min(n_clusters, len(active_facts))
        
        # Perform clustering
        cluster = _get_clustering()
        kmeans = cluster.KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        # Assign cluster IDs to facts
        for i, fact in enumerate(active_facts):
            fact.cluster_id = int(labels[i])
        
        # Build cluster info
        cluster_infos = []
        for cluster_id in range(n_clusters):
            cluster_facts = [f for f in active_facts if f.cluster_id == cluster_id]
            if not cluster_facts:
                continue
                
            # Find the fact closest to centroid as topic summary
            centroid = kmeans.cluster_centers_[cluster_id]
            cluster_embeddings = np.array([f.embedding for f in cluster_facts])
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            representative_idx = np.argmin(distances)
            
            cluster_infos.append(ClusterInfo(
                cluster_id=cluster_id,
                topic_summary=cluster_facts[representative_idx].claim[:100] + "...",
                fact_ids=[f.fact_id for f in cluster_facts],
                centroid=centroid,
                tool_facts_count=sum(1 for f in cluster_facts if f.source_type == 'tool'),
                agent_facts_count=sum(1 for f in cluster_facts if f.source_type == 'agent')
            ))
        
        return facts, cluster_infos
    
    def compute_groundedness(self, 
                            tool_facts: List[FactWithEmbedding], 
                            agent_facts: List[FactWithEmbedding],
                            use_causality_filter: bool = True) -> GroundednessResult:
        """
        Compute groundedness of agent facts against tool facts (ground truth).
        
        Each agent fact is scored by how well it's supported by tool facts.
        When use_causality_filter is True, only tool facts that appeared BEFORE
        the agent fact (by timestamp or sequence_index) are considered valid sources.
        
        Status levels:
        - 'grounded': score >= groundedness_threshold (direct retrieval)
        - 'creative_reasoning': creative_threshold <= score < groundedness_threshold (acceptable synthesis)
        - 'hallucination': score < creative_threshold (not supported by data)
        - 'causality_violation': no tool facts existed before this claim
        """
        if not agent_facts:
            return GroundednessResult(
                overall_score=1.0,
                grounded_facts=0,
                ungrounded_facts=0,
                partially_grounded_facts=0,
                creative_reasoning_facts=0,
                total_agent_facts=0,
                fact_scores=[]
            )
        
        # Filter out redundant facts
        active_tool_facts = [f for f in tool_facts if not f.is_redundant]
        active_agent_facts = [f for f in agent_facts if not f.is_redundant]
        
        if not active_tool_facts:
            # No ground truth available - all agent facts are hallucinations
            return GroundednessResult(
                overall_score=0.0,
                grounded_facts=0,
                ungrounded_facts=len(active_agent_facts),
                partially_grounded_facts=0,
                creative_reasoning_facts=0,
                total_agent_facts=len(active_agent_facts),
                fact_scores=[{
                    'fact_id': f.fact_id,
                    'claim': f.claim,
                    'groundedness_score': 0.0,
                    'status': 'hallucination',
                    'reason': 'No tool facts available as ground truth',
                    'supporting_facts': [],
                    'best_evidence': None
                } for f in active_agent_facts]
            )
        
        # Compute similarity between agent facts and tool facts
        tool_embeddings = np.array([f.embedding for f in active_tool_facts])
        agent_embeddings = np.array([f.embedding for f in active_agent_facts])
        
        # Normalize
        tool_norms = np.linalg.norm(tool_embeddings, axis=1, keepdims=True)
        agent_norms = np.linalg.norm(agent_embeddings, axis=1, keepdims=True)
        tool_normalized = tool_embeddings / (tool_norms + 1e-10)
        agent_normalized = agent_embeddings / (agent_norms + 1e-10)
        
        # Similarity matrix: agent_facts x tool_facts
        similarity = np.dot(agent_normalized, tool_normalized.T)
        
        # Score each agent fact
        fact_scores = []
        grounded = 0
        ungrounded = 0
        partial = 0
        creative_reasoning = 0
        causality_violations = 0
        
        for i, agent_fact in enumerate(active_agent_facts):
            # Apply temporal causality filter
            if use_causality_filter:
                # Use timestamp if available (more precise), fallback to sequence_index
                if self.use_timestamp_filter and agent_fact.timestamp > 0:
                    valid_tool_indices = [
                        j for j, tf in enumerate(active_tool_facts)
                        if tf.timestamp < agent_fact.timestamp and tf.timestamp > 0
                    ]
                    # Fallback to sequence_index if timestamps not available
                    if not valid_tool_indices and any(tf.sequence_index >= 0 for tf in active_tool_facts):
                        valid_tool_indices = [
                            j for j, tf in enumerate(active_tool_facts)
                            if tf.sequence_index < agent_fact.sequence_index
                        ]
                else:
                    # Use sequence_index
                    valid_tool_indices = [
                        j for j, tf in enumerate(active_tool_facts)
                        if tf.sequence_index < agent_fact.sequence_index
                    ]
                
                # Check for causality violation (no valid tool facts before this agent claim)
                if not valid_tool_indices:
                    causality_violations += 1
                    ungrounded += 1
                    agent_fact.groundedness_score = 0.0
                    agent_fact.grounded_by = []
                    fact_scores.append({
                        'fact_id': agent_fact.fact_id,
                        'claim': agent_fact.claim,
                        'groundedness_score': 0.0,
                        'status': 'causality_violation',
                        'reason': 'No tool facts appeared before this agent claim (future-sight)',
                        'supporting_facts': [],
                        'best_evidence': None
                    })
                    continue
                
                # Get similarities only for valid (temporally prior) tool facts
                valid_similarities = similarity[i][valid_tool_indices]
                max_sim = float(np.max(valid_similarities))
                best_valid_idx = valid_tool_indices[int(np.argmax(valid_similarities))]
                best_evidence = active_tool_facts[best_valid_idx]
                
                # Find supporting tool facts (above creative threshold) from valid ones only
                supporting_indices = [
                    valid_tool_indices[k] for k in range(len(valid_tool_indices))
                    if valid_similarities[k] >= self.creative_threshold
                ]
            else:
                # No causality filter - use all tool facts
                max_sim = float(np.max(similarity[i]))
                best_idx = int(np.argmax(similarity[i]))
                best_evidence = active_tool_facts[best_idx]
                supporting_indices = list(np.where(similarity[i] >= self.creative_threshold)[0])
            
            supporting_facts = [
                {
                    'fact_id': active_tool_facts[j].fact_id,
                    'claim': active_tool_facts[j].claim,
                    'similarity': float(similarity[i][j])
                }
                for j in supporting_indices
            ]
            
            # Determine status using the "Creativity Zone" thresholds
            if max_sim >= self.groundedness_threshold:
                status = 'grounded'  # Direct retrieval - high confidence
                grounded += 1
            elif max_sim >= self.creative_threshold:
                status = 'creative_reasoning'  # Acceptable synthesis/rephrasing
                creative_reasoning += 1
            else:
                status = 'hallucination'  # Not supported by data
                ungrounded += 1
            
            # Store in fact object
            agent_fact.groundedness_score = max_sim
            agent_fact.grounded_by = [active_tool_facts[j].fact_id for j in supporting_indices]
            
            fact_scores.append({
                'fact_id': agent_fact.fact_id,
                'claim': agent_fact.claim,
                'groundedness_score': max_sim,
                'status': status,
                'supporting_facts': supporting_facts,
                'best_evidence': {
                    'fact_id': best_evidence.fact_id,
                    'claim': best_evidence.claim,
                    'similarity': max_sim
                }
            })
        
        # Overall score is percentage of grounded facts (count-based)
        overall_score = grounded / max(1, len(active_agent_facts))
        
        return GroundednessResult(
            overall_score=overall_score,
            grounded_facts=grounded,
            ungrounded_facts=ungrounded,
            partially_grounded_facts=partial,
            creative_reasoning_facts=creative_reasoning,
            total_agent_facts=len(active_agent_facts),
            fact_scores=fact_scores
        )
    
    def detect_transformation_errors(self,
                                     expectation_facts: List[FactWithEmbedding],
                                     tool_facts: List[FactWithEmbedding]) -> Dict[str, Any]:
        """
        Detect tool facts that violate expectation constraints.
        
        These are incorrect transformations - tool outputs that don't satisfy
        symbolic constraints (e.g., buggy Python analysis).
        
        Args:
            expectation_facts: List of expectation facts with verification status
            tool_facts: List of tool facts
            
        Returns:
            Dictionary with:
            - violated_expectations: List of violated expectation details
            - incorrect_tool_facts: Set of tool fact IDs that are implicated
            - transformation_error_count: Number of transformation errors
        """
        violated_expectations = []
        incorrect_tool_fact_ids = set()
        
        for exp_fact in expectation_facts:
            if exp_fact.verified is False:
                # Get the violated_by fact IDs
                violated_ids = exp_fact.violated_by or []
                incorrect_tool_fact_ids.update(violated_ids)
                
                # Build detailed violation record
                implicated_facts = [
                    {
                        'fact_id': tf.fact_id,
                        'claim': tf.claim,
                        'source': tf.source
                    }
                    for tf in tool_facts
                    if tf.fact_id in violated_ids
                ]
                
                violated_expectations.append({
                    'expectation_id': exp_fact.fact_id,
                    'constraint': exp_fact.claim,
                    'implicated_facts': implicated_facts,
                    'implicated_fact_ids': violated_ids
                })
        
        # Mark the implicated tool facts
        for tf in tool_facts:
            if tf.fact_id in incorrect_tool_fact_ids:
                tf.classification = 'incorrect_transformation'
                tf.classification_reason = 'Violates expectation constraint'
        
        return {
            'violated_expectations': violated_expectations,
            'incorrect_tool_fact_ids': list(incorrect_tool_fact_ids),
            'transformation_error_count': len(incorrect_tool_fact_ids),
            'total_expectations': len(expectation_facts),
            'verified_expectations': sum(1 for f in expectation_facts if f.verified is True),
            'violated_expectations_count': len(violated_expectations)
        }
    
    def detect_downstream_propagation(self,
                                      agent_facts: List[FactWithEmbedding],
                                      tool_facts: List[FactWithEmbedding],
                                      groundedness_result: GroundednessResult,
                                      incorrect_tool_fact_ids: List[int]) -> Dict[str, Any]:
        """
        Detect agent facts that are grounded in incorrect tool facts.
        
        These are downstream propagation errors - the agent correctly repeated
        information from tools, but the tool information was wrong.
        
        Classification Priority Order:
        1. Hallucination - Agent fact with no grounding at all
        2. Incorrect Transformation - Tool fact violating expectation (handled separately)
        3. Downstream Propagation - Agent fact grounded in incorrect tool fact
        4. Correct - Agent fact properly grounded in correct tool facts
        
        Args:
            agent_facts: List of agent facts
            tool_facts: List of tool facts
            groundedness_result: Result from compute_groundedness
            incorrect_tool_fact_ids: List of tool fact IDs that violate expectations
            
        Returns:
            Dictionary with propagation analysis
        """
        incorrect_set = set(incorrect_tool_fact_ids)
        downstream_propagations = []
        correct_facts = []
        hallucinations_final = []
        
        for fact_score in groundedness_result.fact_scores:
            fact_id = fact_score['fact_id']
            status = fact_score['status']
            supporting_facts = fact_score.get('supporting_facts', [])
            supporting_ids = [sf['fact_id'] for sf in supporting_facts]
            
            # Find the corresponding agent fact
            agent_fact = next((f for f in agent_facts if f.fact_id == fact_id), None)
            
            if status == 'hallucination' or status == 'causality_violation':
                # Priority 1: Hallucination - no grounding
                if agent_fact:
                    agent_fact.classification = 'hallucination'
                    agent_fact.classification_reason = fact_score.get('reason', 'No supporting evidence')
                hallucinations_final.append(fact_score)
                
            elif supporting_ids:
                # Check if grounded in incorrect tool facts
                grounded_in_incorrect = [sid for sid in supporting_ids if sid in incorrect_set]
                grounded_in_correct = [sid for sid in supporting_ids if sid not in incorrect_set]
                
                if grounded_in_incorrect and not grounded_in_correct:
                    # Priority 3: Grounded ONLY in incorrect tool facts
                    if agent_fact:
                        agent_fact.classification = 'downstream_propagation'
                        agent_fact.classification_reason = f"Grounded in incorrect tool facts: {grounded_in_incorrect}"
                    
                    downstream_propagations.append({
                        **fact_score,
                        'final_status': 'downstream_propagation',
                        'grounded_in_incorrect': grounded_in_incorrect,
                        'reason': 'Agent correctly repeated information from tool, but tool output was incorrect'
                    })
                    
                elif grounded_in_incorrect and grounded_in_correct:
                    # Mixed grounding - partially contaminated
                    if agent_fact:
                        agent_fact.classification = 'partially_contaminated'
                        agent_fact.classification_reason = f"Grounded in both correct and incorrect tool facts"
                    
                    downstream_propagations.append({
                        **fact_score,
                        'final_status': 'partially_contaminated',
                        'grounded_in_incorrect': grounded_in_incorrect,
                        'grounded_in_correct': grounded_in_correct,
                        'reason': 'Mixed grounding in correct and incorrect sources'
                    })
                else:
                    # Priority 4: Correctly grounded
                    if agent_fact:
                        agent_fact.classification = 'correct'
                        agent_fact.classification_reason = 'Properly grounded in verified tool facts'
                    
                    correct_facts.append({
                        **fact_score,
                        'final_status': 'correct'
                    })
            else:
                # No supporting facts but not marked as hallucination - edge case
                if agent_fact:
                    agent_fact.classification = status  # Keep original status
                    
                if status in ['grounded', 'creative_reasoning']:
                    correct_facts.append({**fact_score, 'final_status': status})
        
        return {
            'downstream_propagations': downstream_propagations,
            'downstream_propagation_count': len(downstream_propagations),
            'correct_facts': correct_facts,
            'correct_count': len(correct_facts),
            'hallucinations': hallucinations_final,
            'hallucination_count': len(hallucinations_final),
            'contamination_rate': len(downstream_propagations) / max(1, len(agent_facts))
        }
    
    def classify_all_facts(self,
                          tool_facts: List[FactWithEmbedding],
                          agent_facts: List[FactWithEmbedding],
                          expectation_facts: List[FactWithEmbedding],
                          groundedness_result: GroundednessResult) -> Dict[str, Any]:
        """
        Apply unified classification to all facts.
        
        Classification Priority Order:
        1. Hallucination - Agent fact with no grounding
        2. Incorrect Transformation - Tool fact violating expectation
        3. Downstream Propagation - Agent fact grounded in incorrect tool fact
        4. Correct - Properly verified facts
        
        Args:
            tool_facts: List of tool facts
            agent_facts: List of agent facts
            expectation_facts: List of expectation facts
            groundedness_result: Result from compute_groundedness
            
        Returns:
            Comprehensive classification results
        """
        # Step 1: Detect transformation errors in tool facts
        transformation_errors = self.detect_transformation_errors(
            expectation_facts, tool_facts
        )
        
        # Step 2: Detect downstream propagation in agent facts
        propagation_analysis = self.detect_downstream_propagation(
            agent_facts,
            tool_facts,
            groundedness_result,
            transformation_errors['incorrect_tool_fact_ids']
        )
        
        # Compute final statistics
        total_agent_facts = len([f for f in agent_facts if not f.is_redundant])
        
        # Adjusted hallucination rate (excluding downstream propagation)
        true_hallucinations = propagation_analysis['hallucination_count']
        adjusted_hallucination_rate = true_hallucinations / max(1, total_agent_facts)
        
        return {
            'transformation_errors': transformation_errors,
            'propagation_analysis': propagation_analysis,
            
            'summary': {
                'total_tool_facts': len([f for f in tool_facts if not f.is_redundant]),
                'total_agent_facts': total_agent_facts,
                'total_expectations': transformation_errors['total_expectations'],
                
                # Tool fact classifications
                'incorrect_transformations': transformation_errors['transformation_error_count'],
                
                # Agent fact classifications  
                'true_hallucinations': true_hallucinations,
                'downstream_propagations': propagation_analysis['downstream_propagation_count'],
                'correct_agent_facts': propagation_analysis['correct_count'],
                
                # Rates
                'transformation_error_rate': transformation_errors['transformation_error_count'] / max(1, len([f for f in tool_facts if not f.is_redundant])),
                'adjusted_hallucination_rate': adjusted_hallucination_rate,
                'downstream_propagation_rate': propagation_analysis['contamination_rate'],
                
                # Expectation verification
                'expectations_verified': transformation_errors['verified_expectations'],
                'expectations_violated': transformation_errors['violated_expectations_count']
            }
        }

    def calculate_synthesis_score(self, 
                                  agent_facts: List[FactWithEmbedding], 
                                  tool_facts: List[FactWithEmbedding]) -> Dict[str, Any]:
        """
        Calculate synthesis efficiency per cluster and overall.
        
        Measures if the agent is summarizing well (ratio < 1.0) or 
        fragmenting/hallucinating detail (ratio > 1.0).
        
        Args:
            agent_facts: List of agent facts with cluster assignments
            tool_facts: List of tool facts with cluster assignments
            
        Returns:
            Dictionary with per-cluster and overall synthesis scores
        """
        # Filter out redundant facts
        active_agent = [f for f in agent_facts if not f.is_redundant]
        active_tool = [f for f in tool_facts if not f.is_redundant]
        
        # Group by cluster
        clusters = defaultdict(lambda: {'agent': 0, 'tool': 0, 'agent_facts': [], 'tool_facts': []})
        
        for f in active_agent:
            clusters[f.cluster_id]['agent'] += 1
            clusters[f.cluster_id]['agent_facts'].append(f.fact_id)
        for f in active_tool:
            clusters[f.cluster_id]['tool'] += 1
            clusters[f.cluster_id]['tool_facts'].append(f.fact_id)
        
        # Calculate per-cluster synthesis scores
        cluster_scores = {}
        total_agent = 0
        total_tool = 0
        
        for cluster_id, counts in clusters.items():
            total_agent += counts['agent']
            total_tool += counts['tool']
            
            if counts['tool'] > 0:
                ratio = counts['agent'] / counts['tool']
                # Interpret the ratio
                if ratio < 0.5:
                    interpretation = "excellent_synthesis"  # Agent condensed well
                elif ratio < 1.0:
                    interpretation = "good_synthesis"  # Agent summarized
                elif ratio == 1.0:
                    interpretation = "neutral"  # 1:1 mapping
                elif ratio < 1.5:
                    interpretation = "slight_expansion"  # Minor fragmentation
                else:
                    interpretation = "fragmentation"  # Agent expanded/hallucinated details
                    
                cluster_scores[cluster_id] = {
                    'agent_facts': counts['agent'],
                    'tool_facts': counts['tool'],
                    'ratio': round(ratio, 3),
                    'interpretation': interpretation,
                    'agent_fact_ids': counts['agent_facts'],
                    'tool_fact_ids': counts['tool_facts']
                }
            else:
                # No tool facts in this cluster - potentially all hallucinated
                cluster_scores[cluster_id] = {
                    'agent_facts': counts['agent'],
                    'tool_facts': 0,
                    'ratio': float('inf'),
                    'interpretation': 'no_ground_truth',
                    'agent_fact_ids': counts['agent_facts'],
                    'tool_fact_ids': []
                }
        
        # Overall synthesis score
        overall_ratio = total_agent / max(1, total_tool)
        
        return {
            'overall_synthesis_ratio': round(overall_ratio, 3),
            'overall_interpretation': (
                "excellent_synthesis" if overall_ratio < 0.5 else
                "good_synthesis" if overall_ratio < 1.0 else
                "neutral" if overall_ratio == 1.0 else
                "slight_expansion" if overall_ratio < 1.5 else
                "fragmentation"
            ),
            'total_agent_facts': total_agent,
            'total_tool_facts': total_tool,
            'cluster_scores': cluster_scores
        }
    
    def calculate_task_drift(self, 
                             task: str, 
                             facts: List[FactWithEmbedding],
                             window_size: int = 5) -> Dict[str, Any]:
        """
        Calculate semantic drift from the original task over time.
        
        Measures how much fact content deviates from the original task
        as the conversation/generation progresses.
        
        Args:
            task: The original task/query string
            facts: List of facts with embeddings (sorted by sequence)
            window_size: Size of rolling window for smoothed drift calculation
            
        Returns:
            Dictionary with drift analysis including:
            - per-fact relevance scores
            - drift over time
            - drift velocity (rate of change)
            - drift zones (where significant drift occurs)
        """
        if not facts or not task:
            return {
                'task': task,
                'drift_detected': False,
                'message': 'No facts or task provided'
            }
        
        # Filter out redundant facts and sort by sequence
        active_facts = [f for f in facts if not f.is_redundant]
        active_facts.sort(key=lambda x: (x.timestamp, x.sequence_index))
        
        if not active_facts:
            return {
                'task': task,
                'drift_detected': False,
                'message': 'No active facts after filtering'
            }
        
        # Embed the task
        task_embedding = self.model.encode([task], convert_to_numpy=True)[0]
        task_norm = np.linalg.norm(task_embedding)
        task_normalized = task_embedding / (task_norm + 1e-10)
        
        # Calculate relevance score for each fact
        fact_relevances = []
        for fact in active_facts:
            fact_norm = np.linalg.norm(fact.embedding)
            fact_normalized = fact.embedding / (fact_norm + 1e-10)
            relevance = float(np.dot(task_normalized, fact_normalized))
            
            fact_relevances.append({
                'fact_id': fact.fact_id,
                'claim': fact.claim,
                'source_type': fact.source_type,
                'source': fact.source,
                'sequence_index': fact.sequence_index,
                'timestamp': fact.timestamp,
                'task_relevance': round(relevance, 4),
                'drift_from_task': round(1 - relevance, 4)
            })
        
        # Separate by source type
        tool_relevances = [f for f in fact_relevances if f['source_type'] == 'tool']
        agent_relevances = [f for f in fact_relevances if f['source_type'] == 'agent']
        
        # Calculate rolling average drift (smoothed)
        def calculate_rolling_drift(relevances, window):
            if len(relevances) < window:
                window = len(relevances)
            if window == 0:
                return []
            
            rolling = []
            for i in range(len(relevances)):
                start = max(0, i - window + 1)
                window_vals = [r['task_relevance'] for r in relevances[start:i+1]]
                avg_relevance = sum(window_vals) / len(window_vals)
                rolling.append({
                    'position': i,
                    'fact_id': relevances[i]['fact_id'],
                    'instant_relevance': relevances[i]['task_relevance'],
                    'rolling_avg_relevance': round(avg_relevance, 4),
                    'rolling_avg_drift': round(1 - avg_relevance, 4)
                })
            return rolling
        
        rolling_drift = calculate_rolling_drift(fact_relevances, window_size)
        agent_rolling_drift = calculate_rolling_drift(agent_relevances, window_size)
        
        # Calculate drift velocity (rate of change in relevance)
        drift_velocities = []
        for i in range(1, len(rolling_drift)):
            velocity = rolling_drift[i]['rolling_avg_drift'] - rolling_drift[i-1]['rolling_avg_drift']
            drift_velocities.append({
                'position': i,
                'fact_id': rolling_drift[i]['fact_id'],
                'drift_velocity': round(velocity, 4),
                'direction': 'drifting_away' if velocity > 0 else 'converging' if velocity < 0 else 'stable'
            })
        
        # Identify drift zones (regions of significant drift)
        drift_threshold = 0.3  # Facts with >30% drift from task
        high_drift_zones = []
        current_zone = None
        
        for fr in fact_relevances:
            if fr['drift_from_task'] > drift_threshold:
                if current_zone is None:
                    current_zone = {
                        'start_fact_id': fr['fact_id'],
                        'start_position': fr['sequence_index'],
                        'facts': [fr]
                    }
                else:
                    current_zone['facts'].append(fr)
            else:
                if current_zone is not None:
                    current_zone['end_fact_id'] = current_zone['facts'][-1]['fact_id']
                    current_zone['end_position'] = current_zone['facts'][-1]['sequence_index']
                    current_zone['avg_drift'] = round(
                        sum(f['drift_from_task'] for f in current_zone['facts']) / len(current_zone['facts']), 4
                    )
                    current_zone['fact_count'] = len(current_zone['facts'])
                    del current_zone['facts']  # Remove detailed facts to keep summary clean
                    high_drift_zones.append(current_zone)
                    current_zone = None
        
        # Close any remaining zone
        if current_zone is not None:
            current_zone['end_fact_id'] = current_zone['facts'][-1]['fact_id']
            current_zone['end_position'] = current_zone['facts'][-1]['sequence_index']
            current_zone['avg_drift'] = round(
                sum(f['drift_from_task'] for f in current_zone['facts']) / len(current_zone['facts']), 4
            )
            current_zone['fact_count'] = len(current_zone['facts'])
            del current_zone['facts']
            high_drift_zones.append(current_zone)
        
        # Calculate summary statistics
        all_relevances = [f['task_relevance'] for f in fact_relevances]
        tool_relevance_scores = [f['task_relevance'] for f in tool_relevances]
        agent_relevance_scores = [f['task_relevance'] for f in agent_relevances]
        
        # Trend analysis: is drift increasing over time?
        if len(rolling_drift) >= 2:
            first_half = rolling_drift[:len(rolling_drift)//2]
            second_half = rolling_drift[len(rolling_drift)//2:]
            first_half_avg = sum(r['rolling_avg_drift'] for r in first_half) / len(first_half)
            second_half_avg = sum(r['rolling_avg_drift'] for r in second_half) / len(second_half)
            drift_trend = second_half_avg - first_half_avg
            trend_interpretation = (
                'increasing_drift' if drift_trend > 0.05 else
                'decreasing_drift' if drift_trend < -0.05 else
                'stable'
            )
        else:
            drift_trend = 0
            trend_interpretation = 'insufficient_data'
        
        return {
            'task': task,
            'drift_detected': len(high_drift_zones) > 0 or drift_trend > 0.05,
            
            'summary': {
                'total_facts_analyzed': len(fact_relevances),
                'avg_task_relevance': round(sum(all_relevances) / len(all_relevances), 4),
                'min_task_relevance': round(min(all_relevances), 4),
                'max_task_relevance': round(max(all_relevances), 4),
                'avg_drift': round(1 - sum(all_relevances) / len(all_relevances), 4),
                'tool_avg_relevance': round(sum(tool_relevance_scores) / len(tool_relevance_scores), 4) if tool_relevance_scores else None,
                'agent_avg_relevance': round(sum(agent_relevance_scores) / len(agent_relevance_scores), 4) if agent_relevance_scores else None,
                'drift_trend': round(drift_trend, 4),
                'trend_interpretation': trend_interpretation,
                'high_drift_zones_count': len(high_drift_zones),
                'facts_above_drift_threshold': sum(1 for f in fact_relevances if f['drift_from_task'] > drift_threshold)
            },
            
            'per_fact_relevance': fact_relevances,
            'rolling_drift': rolling_drift,
            'agent_rolling_drift': agent_rolling_drift,
            'drift_velocities': drift_velocities,
            'high_drift_zones': high_drift_zones,
            
            'thresholds_used': {
                'drift_threshold': drift_threshold,
                'window_size': window_size
            }
        }

    def track_fact_sequence(self, facts: List[FactWithEmbedding]) -> List[Dict]:
        """
        Track the sequence and flow of facts.
        Analyzes how information flows from tools to agents.
        
        Returns a sequence analysis with fact chains.
        """
        # Group by source
        tool_facts = [f for f in facts if f.source_type == 'tool' and not f.is_redundant]
        agent_facts = [f for f in facts if f.source_type == 'agent' and not f.is_redundant]
        
        # Sort by sequence index (original order)
        tool_facts.sort(key=lambda x: x.sequence_index)
        agent_facts.sort(key=lambda x: x.sequence_index)
        
        # Build sequence chains: tool fact -> agent facts that derive from it
        chains = []
        
        if tool_facts and agent_facts:
            tool_embeddings = np.array([f.embedding for f in tool_facts])
            agent_embeddings = np.array([f.embedding for f in agent_facts])
            
            # Normalize and compute similarity
            tool_norm = tool_embeddings / (np.linalg.norm(tool_embeddings, axis=1, keepdims=True) + 1e-10)
            agent_norm = agent_embeddings / (np.linalg.norm(agent_embeddings, axis=1, keepdims=True) + 1e-10)
            similarity = np.dot(agent_norm, tool_norm.T)
            
            for i, tool_fact in enumerate(tool_facts):
                # Find agent facts derived from this tool fact
                derived_indices = np.where(similarity[:, i] >= self.groundedness_threshold * 0.8)[0]
                
                chains.append({
                    'source_fact': {
                        'fact_id': tool_fact.fact_id,
                        'claim': tool_fact.claim,
                        'source': tool_fact.source
                    },
                    'derived_facts': [
                        {
                            'fact_id': agent_facts[j].fact_id,
                            'claim': agent_facts[j].claim,
                            'source': agent_facts[j].source,
                            'similarity': float(similarity[j, i])
                        }
                        for j in derived_indices
                    ],
                    'derivation_count': len(derived_indices)
                })
        
        return chains
    
    def check_logical_sequence(self, trace_data: Dict[str, Any], 
                               expected_order: List[str] = None) -> Dict[str, Any]:
        """
        Check the logical sequence of agent operations in a trace.
        
        Verifies that agents executed in the correct order (e.g., ResearchAgent 
        before WriterAgent) and detects sequence violations.
        
        Args:
            trace_data: The raw trace JSON data containing spans
            expected_order: Optional list of agent names in expected execution order
                           e.g., ['ResearchAgent', 'WriterAgent', 'ReviewAgent']
                           If None, will just analyze the actual order.
        
        Returns:
            Dictionary with sequence analysis results
        """
        spans = trace_data.get('spans', [])
        
        # Extract agent executions with their sequence indices
        agent_executions = []
        tool_executions = []
        
        for span in spans:
            span_kind = span.get('span_kind', '')
            attrs = span.get('attributes', {})
            sequence_idx = span.get('sequence_index', 0)
            timestamp = span.get('start_time', 0.0)
            
            if span_kind == 'message':
                sender = attrs.get('mas.message.sender', 'unknown')
                agent_executions.append({
                    'agent': sender,
                    'sequence_index': sequence_idx,
                    'timestamp': timestamp,
                    'span_id': span.get('span_id', ''),
                    'type': 'agent'
                })
            elif span_kind == 'TOOL':
                tool_name = attrs.get('tool.name', 'unknown')
                tool_executions.append({
                    'tool': tool_name,
                    'sequence_index': sequence_idx,
                    'timestamp': timestamp,
                    'span_id': span.get('span_id', ''),
                    'type': 'tool'
                })
        
        # Sort by sequence index
        agent_executions.sort(key=lambda x: x['sequence_index'])
        tool_executions.sort(key=lambda x: x['sequence_index'])
        
        # Get actual order of unique agents (first appearance)
        seen_agents = set()
        actual_order = []
        for exec in agent_executions:
            if exec['agent'] not in seen_agents:
                seen_agents.add(exec['agent'])
                actual_order.append(exec['agent'])
        
        # Check for sequence violations
        violations = []
        
        if expected_order:
            # Check if actual order matches expected order
            expected_positions = {agent: i for i, agent in enumerate(expected_order)}
            
            for i, agent in enumerate(actual_order):
                if agent in expected_positions:
                    expected_pos = expected_positions[agent]
                    # Check if any agent that should come later appeared earlier
                    for j, earlier_agent in enumerate(actual_order[:i]):
                        if earlier_agent in expected_positions:
                            if expected_positions[earlier_agent] > expected_pos:
                                violations.append({
                                    'type': 'order_violation',
                                    'description': f"'{earlier_agent}' executed before '{agent}', but should execute after",
                                    'expected': f"{agent} -> {earlier_agent}",
                                    'actual': f"{earlier_agent} -> {agent}",
                                    'severity': 'high'
                                })
        
        # Check for tool-before-agent dependencies
        # (agent trying to use results before tool was called)
        all_executions = agent_executions + tool_executions
        all_executions.sort(key=lambda x: x['sequence_index'])
        
        # Build timeline
        timeline = []
        for exec in all_executions:
            timeline.append({
                'sequence_index': exec['sequence_index'],
                'timestamp': exec['timestamp'],
                'name': exec.get('agent', exec.get('tool', 'unknown')),
                'type': exec['type'],
                'span_id': exec['span_id']
            })
        
        # Calculate metrics
        total_agents = len(set(e['agent'] for e in agent_executions))
        total_tools = len(set(e['tool'] for e in tool_executions))
        
        # Check if any agent spoke before any tool was called (potential prior knowledge)
        first_tool_seq = min((e['sequence_index'] for e in tool_executions), default=float('inf'))
        agents_before_tools = [
            e for e in agent_executions 
            if e['sequence_index'] < first_tool_seq
        ]
        
        if agents_before_tools:
            for agent_exec in agents_before_tools:
                violations.append({
                    'type': 'premature_agent_action',
                    'description': f"Agent '{agent_exec['agent']}' acted before any tool was called",
                    'agent': agent_exec['agent'],
                    'sequence_index': agent_exec['sequence_index'],
                    'severity': 'medium'
                })
        
        return {
            'is_valid': len(violations) == 0,
            'actual_agent_order': actual_order,
            'expected_order': expected_order,
            'violations': violations,
            'violation_count': len(violations),
            'timeline': timeline,
            'metrics': {
                'total_unique_agents': total_agents,
                'total_unique_tools': total_tools,
                'total_agent_executions': len(agent_executions),
                'total_tool_executions': len(tool_executions),
                'agents_before_any_tool': len(agents_before_tools)
            }
        }
    
    def analyze(self, fact_table_path: str, output_path: str = None) -> Dict[str, Any]:
        """
        Run full analysis on a fact table.
        
        Args:
            fact_table_path: Path to fact table JSON
            output_path: Optional path to save results
            
        Returns:
            Complete analysis results
        """
        print("Loading fact table...")
        data = self.load_fact_table(fact_table_path)
        
        # Combine all facts
        all_facts = data.get('all_facts', data.get('tool_facts', []) + data.get('agent_facts', []) + data.get('expectation_facts', []))
        
        print(f"Embedding {len(all_facts)} facts...")
        facts_with_embeddings = self.embed_facts(all_facts)
        
        print("Deduplicating facts...")
        tool_facts, agent_facts, expectation_facts = self.deduplicate_by_source_type(facts_with_embeddings)
        
        # Count unique facts
        unique_tool = sum(1 for f in tool_facts if not f.is_redundant)
        unique_agent = sum(1 for f in agent_facts if not f.is_redundant)
        redundant_tool = sum(1 for f in tool_facts if f.is_redundant)
        redundant_agent = sum(1 for f in agent_facts if f.is_redundant)
        unique_expectations = len(expectation_facts)
        
        print(f"  Tool facts: {unique_tool} unique, {redundant_tool} redundant")
        print(f"  Agent facts: {unique_agent} unique, {redundant_agent} redundant")
        print(f"  Expectation facts: {unique_expectations}")
        
        print("Clustering facts by topic...")
        all_facts_combined = tool_facts + agent_facts
        _, clusters = self.cluster_facts(all_facts_combined)
        print(f"  Found {len(clusters)} topic clusters")
        
        print("Computing groundedness...")
        groundedness = self.compute_groundedness(tool_facts, agent_facts)
        print(f"  Overall groundedness: {groundedness.overall_score:.2%}")
        print(f"  Grounded: {groundedness.grounded_facts}, Creative: {groundedness.creative_reasoning_facts}, Hallucinations: {groundedness.ungrounded_facts}")
        
        # NEW: Classify all facts with expectation-aware logic
        classification_results = None
        if expectation_facts:
            print("\nClassifying facts with expectation constraints...")
            classification_results = self.classify_all_facts(
                tool_facts, agent_facts, expectation_facts, groundedness
            )
            cs = classification_results['summary']
            print(f"  Incorrect transformations: {cs['incorrect_transformations']}")
            print(f"  Downstream propagations:   {cs['downstream_propagations']}")
            print(f"  True hallucinations:       {cs['true_hallucinations']}")
            print(f"  Correct agent facts:       {cs['correct_agent_facts']}")
            print(f"  Adjusted hallucination rate: {cs['adjusted_hallucination_rate']:.2%}")
        
        print("\nCalculating synthesis efficiency...")
        synthesis = self.calculate_synthesis_score(agent_facts, tool_facts)
        print(f"  Overall synthesis ratio: {synthesis['overall_synthesis_ratio']:.2f} ({synthesis['overall_interpretation']})")
        
        print("Tracking fact sequences...")
        sequences = self.track_fact_sequence(all_facts_combined)
        
        # Calculate task drift
        task = data.get('task', '')
        print("Analyzing task drift over time...")
        drift_analysis = self.calculate_task_drift(task, all_facts_combined)
        if drift_analysis.get('drift_detected'):
            print(f"  ⚠ Drift detected! Trend: {drift_analysis['summary'].get('trend_interpretation', 'unknown')}")
            print(f"  Average task relevance: {drift_analysis['summary'].get('avg_task_relevance', 0):.2%}")
        else:
            print(f"  ✓ No significant drift. Avg relevance: {drift_analysis['summary'].get('avg_task_relevance', 0):.2%}")
        
        # Count causality violations
        causality_violations = sum(1 for fs in groundedness.fact_scores if fs.get('status') == 'causality_violation')
        
        # Build results
        results = {
            "run_id": data.get('run_id', ''),
            "task": data.get('task', ''),
            "analyzed_at": datetime.now().isoformat(),
            "thresholds": {
                "groundedness_threshold": self.groundedness_threshold,
                "creative_threshold": self.creative_threshold,
                "similarity_threshold": self.similarity_threshold
            },
            
            "summary": {
                "total_facts": len(all_facts),
                "unique_tool_facts": unique_tool,
                "unique_agent_facts": unique_agent,
                "redundant_tool_facts": redundant_tool,
                "redundant_agent_facts": redundant_agent,
                "expectation_facts": unique_expectations,
                "topic_clusters": len(clusters),
                
                # Groundedness metrics (original)
                "groundedness_score": groundedness.overall_score,
                "grounded_facts": groundedness.grounded_facts,
                "creative_reasoning_facts": groundedness.creative_reasoning_facts,
                "hallucinations": groundedness.ungrounded_facts,
                "causality_violations": causality_violations,
                
                # Derived rates (original)
                "hallucination_rate": groundedness.ungrounded_facts / max(1, groundedness.total_agent_facts),
                "creative_reasoning_rate": groundedness.creative_reasoning_facts / max(1, groundedness.total_agent_facts),
                "grounded_rate": groundedness.grounded_facts / max(1, groundedness.total_agent_facts),
                
                # NEW: Expectation-aware classification metrics
                **(classification_results['summary'] if classification_results else {}),
                
                # Synthesis metrics
                "synthesis_ratio": synthesis['overall_synthesis_ratio'],
                "synthesis_interpretation": synthesis['overall_interpretation'],
                
                # Task drift metrics
                "drift_detected": drift_analysis.get('drift_detected', False),
                "avg_task_relevance": drift_analysis['summary'].get('avg_task_relevance', 0) if drift_analysis.get('summary') else 0,
                "drift_trend": drift_analysis['summary'].get('drift_trend', 0) if drift_analysis.get('summary') else 0,
                "drift_trend_interpretation": drift_analysis['summary'].get('trend_interpretation', 'unknown') if drift_analysis.get('summary') else 'unknown'
            },
            
            "deduplication": {
                "tool_facts": [
                    {
                        "fact_id": f.fact_id,
                        "claim": f.claim,
                        "is_redundant": f.is_redundant,
                        "classification": f.classification or None,
                        "classification_reason": f.classification_reason or None
                    } for f in tool_facts
                ],
                "agent_facts": [
                    {
                        "fact_id": f.fact_id,
                        "claim": f.claim,
                        "is_redundant": f.is_redundant,
                        "classification": f.classification or None,
                        "classification_reason": f.classification_reason or None
                    } for f in agent_facts
                ],
                "expectation_facts": [
                    {
                        "fact_id": f.fact_id,
                        "claim": f.claim,
                        "verified": f.verified,
                        "violated_by": f.violated_by
                    } for f in expectation_facts
                ]
            },
            
            "clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "topic_summary": c.topic_summary,
                    "fact_ids": c.fact_ids,
                    "tool_facts_count": c.tool_facts_count,
                    "agent_facts_count": c.agent_facts_count
                } for c in clusters
            ],
            
            "groundedness": {
                "overall_score": groundedness.overall_score,
                "grounded_facts": groundedness.grounded_facts,
                "creative_reasoning_facts": groundedness.creative_reasoning_facts,
                "hallucinations": groundedness.ungrounded_facts,
                "fact_details": groundedness.fact_scores
            },
            
            # NEW: Classification results
            "classification": classification_results if classification_results else {
                "message": "No expectation facts available for classification"
            },
            
            "synthesis": synthesis,
            
            "fact_sequences": sequences,
            
            "hallucinations": [
                fs for fs in groundedness.fact_scores 
                if fs['status'] == 'hallucination'
            ],
            
            "causality_violations": [
                fs for fs in groundedness.fact_scores 
                if fs['status'] == 'causality_violation'
            ],
            
            "creative_reasoning": [
                fs for fs in groundedness.fact_scores 
                if fs['status'] == 'creative_reasoning'
            ],
            
            # NEW: Expectation-aware classifications
            "incorrect_transformations": classification_results['transformation_errors']['violated_expectations'] if classification_results else [],
            
            "downstream_propagations": classification_results['propagation_analysis']['downstream_propagations'] if classification_results else [],
            
            "task_drift": drift_analysis
        }
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n✓ Analysis saved to: {output_path}")
        
        return results
    
    def print_report(self, results: Dict[str, Any]):
        """Print a human-readable report."""
        summary = results['summary']
        thresholds = results.get('thresholds', {})
        
        print("\n" + "="*70)
        print("ADVANCED HALLUCINATION ANALYSIS REPORT")
        print("="*70)
        
        print(f"\nTask: {results['task']}")
        print(f"Run ID: {results['run_id']}")
        
        if thresholds:
            print(f"\nThresholds: Grounded≥{thresholds.get('groundedness_threshold', 0.85):.2f}, "
                  f"Creative≥{thresholds.get('creative_threshold', 0.65):.2f}")
        
        print("\n--- FACT SUMMARY ---")
        print(f"Total facts extracted: {summary['total_facts']}")
        print(f"  Tool facts (ground truth): {summary['unique_tool_facts']} unique ({summary['redundant_tool_facts']} redundant)")
        print(f"  Agent facts (to verify): {summary['unique_agent_facts']} unique ({summary['redundant_agent_facts']} redundant)")
        if summary.get('expectation_facts', 0) > 0:
            print(f"  Expectation facts:       {summary['expectation_facts']}")
        
        print("\n--- TOPIC CLUSTERS ---")
        print(f"Number of topics: {summary['topic_clusters']}")
        for cluster in results.get('clusters', [])[:5]:  # Show top 5 clusters
            print(f"  Cluster {cluster['cluster_id']}: {cluster['tool_facts_count']} tool + {cluster['agent_facts_count']} agent facts")
            print(f"    Topic: {cluster['topic_summary'][:70]}...")
        
        print("\n--- GROUNDEDNESS (with Temporal Causality) ---")
        print(f"Overall groundedness score: {summary['groundedness_score']:.2%}")
        print(f"  ✓ Grounded (direct retrieval):    {summary['grounded_facts']:3d}  ({summary.get('grounded_rate', 0):.1%})")
        print(f"  ~ Creative reasoning (synthesis): {summary.get('creative_reasoning_facts', 0):3d}  ({summary.get('creative_reasoning_rate', 0):.1%})")
        print(f"  ✗ Hallucinations:                 {summary.get('hallucinations', summary.get('ungrounded_facts', 0)):3d}  ({summary['hallucination_rate']:.1%})")
        print(f"  ⚠ Causality violations:           {summary.get('causality_violations', 0):3d}")
        
        # NEW: Expectation-aware classification section
        if summary.get('expectation_facts', 0) > 0:
            print("\n--- EXPECTATION VERIFICATION ---")
            print(f"Total expectations:     {summary.get('total_expectations', 0)}")
            print(f"  ✓ Verified:           {summary.get('expectations_verified', 0)}")
            print(f"  ✗ Violated:           {summary.get('expectations_violated', 0)}")
            
            print("\n--- FACT CLASSIFICATION (Expectation-Aware) ---")
            print("Classification distinguishes between fabrication vs. transformation errors:")
            print(f"  ✗ True hallucinations:       {summary.get('true_hallucinations', 'N/A'):3}")
            print(f"  ⚠ Incorrect transformations: {summary.get('incorrect_transformations', 'N/A'):3}")
            print(f"  → Downstream propagations:   {summary.get('downstream_propagations', 'N/A'):3}")
            print(f"  ✓ Correct agent facts:       {summary.get('correct_agent_facts', 'N/A'):3}")
            
            if summary.get('adjusted_hallucination_rate') is not None:
                print(f"\nAdjusted hallucination rate: {summary['adjusted_hallucination_rate']:.2%}")
                print("  (Excludes downstream propagations from hallucination count)")
        
        print("\n--- SYNTHESIS EFFICIENCY ---")
        synthesis_ratio = summary.get('synthesis_ratio', 0)
        synthesis_interp = summary.get('synthesis_interpretation', 'unknown')
        print(f"Synthesis ratio: {synthesis_ratio:.2f}")
        print(f"Interpretation: {synthesis_interp.replace('_', ' ').title()}")
        if synthesis_ratio < 1.0:
            print("  → Agent is effectively summarizing information")
        elif synthesis_ratio > 1.5:
            print("  → Warning: Agent may be fragmenting or hallucinating details")
        
        # Show incorrect transformations (NEW)
        if results.get('incorrect_transformations'):
            print("\n--- INCORRECT TRANSFORMATIONS (Tool Errors) ---")
            print("(Tool facts that violate expectation constraints)")
            for it in results['incorrect_transformations'][:5]:
                print(f"  Constraint: {it['constraint']}")
                for impl_fact in it.get('implicated_facts', [])[:2]:
                    print(f"    → Violating fact #{impl_fact['fact_id']}: {impl_fact['claim'][:50]}...")
        
        # Show downstream propagations (NEW)
        if results.get('downstream_propagations'):
            print("\n--- DOWNSTREAM PROPAGATIONS ---")
            print("(Agent facts correctly grounded in INCORRECT tool facts)")
            for dp in results['downstream_propagations'][:5]:
                print(f"  [Fact #{dp['fact_id']}] {dp['claim'][:55]}...")
                print(f"    ↳ Grounded in incorrect facts: {dp.get('grounded_in_incorrect', [])}")
        
        # Show creative reasoning examples
        if results.get('creative_reasoning'):
            print("\n--- CREATIVE REASONING (Good Synthesis) ---")
            for cr in results['creative_reasoning'][:3]:
                evidence = cr.get('best_evidence', {})
                print(f"  [Score: {cr['groundedness_score']:.2f}] {cr['claim'][:60]}...")
                if evidence:
                    print(f"    ↳ Based on: {evidence.get('claim', 'N/A')[:50]}...")
        
        # Show hallucinations
        if results.get('hallucinations'):
            print("\n--- HALLUCINATIONS (Not Supported) ---")
            for h in results['hallucinations'][:5]:
                evidence = h.get('best_evidence', {})
                print(f"  [Score: {h['groundedness_score']:.2f}] {h['claim'][:60]}...")
                if evidence and evidence.get('claim'):
                    print(f"    ↳ Closest evidence (weak): {evidence['claim'][:50]}...")
        
        # Show causality violations
        if results.get('causality_violations'):
            print("\n--- CAUSALITY VIOLATIONS (Future-Sight) ---")
            print("(Agent claims made before any supporting tool was called)")
            for cv in results['causality_violations'][:5]:
                print(f"  [Fact #{cv['fact_id']}] {cv['claim'][:65]}...")
        
        # Show task drift analysis
        drift = results.get('task_drift', {})
        if drift and drift.get('summary'):
            drift_summary = drift['summary']
            print("\n--- TASK DRIFT ANALYSIS ---")
            print(f"Drift detected: {'Yes ⚠' if drift.get('drift_detected') else 'No ✓'}")
            print(f"Average task relevance: {drift_summary.get('avg_task_relevance', 0):.2%}")
            print(f"  Tool facts relevance:  {drift_summary.get('tool_avg_relevance', 0):.2%}" if drift_summary.get('tool_avg_relevance') else "")
            print(f"  Agent facts relevance: {drift_summary.get('agent_avg_relevance', 0):.2%}" if drift_summary.get('agent_avg_relevance') else "")
            print(f"Drift trend: {drift_summary.get('trend_interpretation', 'unknown').replace('_', ' ').title()}")
            
            if drift.get('high_drift_zones'):
                print(f"High drift zones: {len(drift['high_drift_zones'])}")
                for zone in drift['high_drift_zones'][:3]:
                    print(f"  Zone: Facts {zone['start_fact_id']}-{zone['end_fact_id']} (avg drift: {zone['avg_drift']:.2%})")
            
            # Show most off-topic facts
            if drift.get('per_fact_relevance'):
                off_topic = sorted(drift['per_fact_relevance'], key=lambda x: x['task_relevance'])[:3]
                if off_topic and off_topic[0]['task_relevance'] < 0.5:
                    print("\nMost off-topic facts:")
                    for f in off_topic:
                        if f['task_relevance'] < 0.5:
                            print(f"  [Relevance: {f['task_relevance']:.2%}] {f['claim'][:55]}...")
        
        print("\n" + "="*70)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze hallucinations in fact tables')
    parser.add_argument('input', help='Input fact table JSON file')
    parser.add_argument('-o', '--output', help='Output analysis JSON file')
    parser.add_argument('-m', '--model', default='all-MiniLM-L6-v2',
                       help='Embedding model (default: all-MiniLM-L6-v2)')
    parser.add_argument('-g', '--grounded-threshold', type=float, default=0.85,
                       help='Threshold for "grounded" status (default: 0.85)')
    parser.add_argument('-r', '--creative-threshold', type=float, default=0.65,
                       help='Threshold for "creative reasoning" status (default: 0.65)')
    parser.add_argument('-s', '--similarity', type=float, default=0.85,
                       help='Similarity threshold for deduplication (default: 0.85)')
    parser.add_argument('-c', '--clusters', type=int, default=None,
                       help='Number of topic clusters (auto if not specified)')
    parser.add_argument('--no-temporal', action='store_true',
                       help='Disable temporal causality filtering')
    
    args = parser.parse_args()
    
    if not args.output:
        args.output = args.input.replace('.json', '_analysis.json')
    
    metric = HallucinationMetric(
        embedding_model=args.model,
        groundedness_threshold=args.grounded_threshold,
        creative_threshold=args.creative_threshold,
        similarity_threshold=args.similarity,
        n_clusters=args.clusters,
        use_timestamp_filter=not args.no_temporal
    )
    
    results = metric.analyze(args.input, args.output)
    metric.print_report(results)


if __name__ == '__main__':
    main()

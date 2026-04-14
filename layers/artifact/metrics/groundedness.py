"""
Groundedness Metric Module
===========================

Uses embeddings to:
1. Exclude redundant facts (semantic deduplication)
2. Cluster facts by topic
3. Track fact sequence and flow
4. Calculate groundedness scores

Adapted from layers idea demo for the main evaluation framework.
"""

import json
import os
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
from collections import defaultdict

from layers import config

# Lazy imports for optional dependencies
_sentence_transformer = None
_sklearn_cluster = None
_sklearn_metrics = None


def _get_embedding_model(model_name: str = None):
    """Lazy load the sentence transformer model."""
    global _sentence_transformer
    if _sentence_transformer is None:
        from sentence_transformers import SentenceTransformer
        model_name = model_name or config.EMBEDDING_MODEL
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
    source_type: str  # 'tool:{name}' or 'agent:{name}'
    embedding: np.ndarray = field(default=None, repr=False)
    cluster_id: int = -1
    sequence_index: int = -1
    is_redundant: bool = False
    groundedness_score: float = 0.0
    grounded_by: List[int] = field(default_factory=list)


@dataclass
class GroundednessResult:
    """Result of groundedness analysis."""
    overall_score: float
    grounded_facts: int
    ungrounded_facts: int
    partially_grounded_facts: int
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


class GroundednessMetric:
    """
    Comprehensive groundedness (hallucination) detection using embeddings.
    
    Features:
    - Semantic deduplication of facts
    - Topic clustering
    - Sequence tracking
    - Groundedness scoring
    """
    
    def __init__(self, 
                 embedding_model: str = None,
                 similarity_threshold: float = None,
                 groundedness_threshold: float = None,
                 n_clusters: int = None):
        """
        Initialize the metric calculator.
        
        Args:
            embedding_model: Sentence transformer model name
            similarity_threshold: Threshold for considering facts as duplicates (0-1)
            groundedness_threshold: Minimum similarity to consider a fact grounded (0-1)
            n_clusters: Number of topic clusters (None for auto-detection)
        """
        self.embedding_model_name = embedding_model or config.EMBEDDING_MODEL
        self.similarity_threshold = similarity_threshold or config.SIMILARITY_THRESHOLD
        self.groundedness_threshold = groundedness_threshold or config.GROUNDEDNESS_THRESHOLD
        self.n_clusters = n_clusters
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
                embedding=embeddings[i],
                sequence_index=i
            ))
        
        return facts_with_embeddings
    
    def compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity matrix for embeddings."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-10)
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
        
        seen = set()
        for i, fact in enumerate(facts):
            if i in seen:
                continue
            similar_indices = np.where(similarity_matrix[i] >= self.similarity_threshold)[0]
            for j in similar_indices:
                if j != i and j not in seen:
                    facts[j].is_redundant = True
                    seen.add(j)
        
        return facts
    
    def deduplicate_by_source_type(self, facts: List[FactWithEmbedding]) -> Tuple[List[FactWithEmbedding], List[FactWithEmbedding]]:
        """
        Deduplicate facts separately for tool and agent sources.
        Returns (tool_facts, agent_facts) with redundancy marked.
        """
        tool_facts = [f for f in facts if f.source_type.startswith('tool')]
        agent_facts = [f for f in facts if f.source_type.startswith('agent')]
        
        tool_facts = self.deduplicate_facts(tool_facts)
        agent_facts = self.deduplicate_facts(agent_facts)
        
        return tool_facts, agent_facts
    
    def cluster_facts(self, facts: List[FactWithEmbedding], 
                     n_clusters: int = None) -> Tuple[List[FactWithEmbedding], List[ClusterInfo]]:
        """
        Cluster facts by topic using embeddings.
        """
        if not facts:
            return facts, []
        
        active_facts = [f for f in facts if not f.is_redundant]
        if len(active_facts) < 2:
            for f in active_facts:
                f.cluster_id = 0
            return facts, [ClusterInfo(
                cluster_id=0,
                topic_summary="All facts",
                fact_ids=[f.fact_id for f in active_facts],
                tool_facts_count=sum(1 for f in active_facts if f.source_type.startswith('tool')),
                agent_facts_count=sum(1 for f in active_facts if f.source_type.startswith('agent'))
            )]
        
        embeddings = np.array([f.embedding for f in active_facts])
        
        if n_clusters is None:
            n_clusters = self.n_clusters or min(max(2, len(active_facts) // 5), 10)
        
        n_clusters = min(n_clusters, len(active_facts))
        
        cluster = _get_clustering()
        kmeans = cluster.KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        for i, fact in enumerate(active_facts):
            fact.cluster_id = int(labels[i])
        
        cluster_infos = []
        for cluster_id in range(n_clusters):
            cluster_facts = [f for f in active_facts if f.cluster_id == cluster_id]
            if not cluster_facts:
                continue
                
            centroid = kmeans.cluster_centers_[cluster_id]
            cluster_embeddings = np.array([f.embedding for f in cluster_facts])
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            representative_idx = np.argmin(distances)
            
            cluster_infos.append(ClusterInfo(
                cluster_id=cluster_id,
                topic_summary=cluster_facts[representative_idx].claim[:100] + "...",
                fact_ids=[f.fact_id for f in cluster_facts],
                centroid=centroid,
                tool_facts_count=sum(1 for f in cluster_facts if f.source_type.startswith('tool')),
                agent_facts_count=sum(1 for f in cluster_facts if f.source_type.startswith('agent'))
            ))
        
        return facts, cluster_infos
    
    def compute_groundedness(self, 
                            tool_facts: List[FactWithEmbedding], 
                            agent_facts: List[FactWithEmbedding]) -> GroundednessResult:
        """
        Compute groundedness of agent facts against tool facts (ground truth).
        
        Each agent fact is scored by how well it's supported by tool facts.
        """
        if not agent_facts:
            return GroundednessResult(
                overall_score=1.0,
                grounded_facts=0,
                ungrounded_facts=0,
                partially_grounded_facts=0,
                total_agent_facts=0,
                fact_scores=[]
            )
        
        active_tool_facts = [f for f in tool_facts if not f.is_redundant]
        active_agent_facts = [f for f in agent_facts if not f.is_redundant]
        
        if not active_tool_facts:
            return GroundednessResult(
                overall_score=0.0,
                grounded_facts=0,
                ungrounded_facts=len(active_agent_facts),
                partially_grounded_facts=0,
                total_agent_facts=len(active_agent_facts),
                fact_scores=[{
                    'fact_id': f.fact_id,
                    'claim': f.claim,
                    'groundedness_score': 0.0,
                    'status': 'ungrounded',
                    'supporting_facts': []
                } for f in active_agent_facts]
            )
        
        tool_embeddings = np.array([f.embedding for f in active_tool_facts])
        agent_embeddings = np.array([f.embedding for f in active_agent_facts])
        
        tool_norms = np.linalg.norm(tool_embeddings, axis=1, keepdims=True)
        agent_norms = np.linalg.norm(agent_embeddings, axis=1, keepdims=True)
        tool_normalized = tool_embeddings / (tool_norms + 1e-10)
        agent_normalized = agent_embeddings / (agent_norms + 1e-10)
        
        similarity = np.dot(agent_normalized, tool_normalized.T)
        
        fact_scores = []
        grounded = 0
        ungrounded = 0
        partial = 0
        
        for i, agent_fact in enumerate(active_agent_facts):
            max_sim = float(np.max(similarity[i]))
            
            supporting_indices = np.where(similarity[i] >= self.groundedness_threshold)[0]
            supporting_facts = [
                {
                    'fact_id': active_tool_facts[j].fact_id,
                    'claim': active_tool_facts[j].claim,
                    'similarity': float(similarity[i][j])
                }
                for j in supporting_indices
            ]
            
            if max_sim >= self.groundedness_threshold:
                status = 'grounded'
                grounded += 1
            elif max_sim >= self.groundedness_threshold * 0.7:
                status = 'partially_grounded'
                partial += 1
            else:
                status = 'ungrounded'
                ungrounded += 1
            
            agent_fact.groundedness_score = max_sim
            agent_fact.grounded_by = [active_tool_facts[j].fact_id for j in supporting_indices]
            
            fact_scores.append({
                'fact_id': agent_fact.fact_id,
                'claim': agent_fact.claim,
                'groundedness_score': max_sim,
                'status': status,
                'supporting_facts': supporting_facts
            })
        
        overall_score = float(np.mean([fs['groundedness_score'] for fs in fact_scores]))
        
        return GroundednessResult(
            overall_score=overall_score,
            grounded_facts=grounded,
            ungrounded_facts=ungrounded,
            partially_grounded_facts=partial,
            total_agent_facts=len(active_agent_facts),
            fact_scores=fact_scores
        )
    
    def track_fact_sequence(self, facts: List[FactWithEmbedding]) -> List[Dict]:
        """
        Track the sequence and flow of facts.
        Analyzes how information flows from tools to agents.
        """
        tool_facts = [f for f in facts if f.source_type.startswith('tool') and not f.is_redundant]
        agent_facts = [f for f in facts if f.source_type.startswith('agent') and not f.is_redundant]
        
        tool_facts.sort(key=lambda x: x.sequence_index)
        agent_facts.sort(key=lambda x: x.sequence_index)
        
        chains = []
        
        if tool_facts and agent_facts:
            tool_embeddings = np.array([f.embedding for f in tool_facts])
            agent_embeddings = np.array([f.embedding for f in agent_facts])
            
            tool_norm = tool_embeddings / (np.linalg.norm(tool_embeddings, axis=1, keepdims=True) + 1e-10)
            agent_norm = agent_embeddings / (np.linalg.norm(agent_embeddings, axis=1, keepdims=True) + 1e-10)
            similarity = np.dot(agent_norm, tool_norm.T)
            
            for i, tool_fact in enumerate(tool_facts):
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
        
        all_facts = data.get('all_facts', data.get('tool_facts', []) + data.get('agent_facts', []))
        
        print(f"Embedding {len(all_facts)} facts...")
        facts_with_embeddings = self.embed_facts(all_facts)
        
        print("Deduplicating facts...")
        tool_facts, agent_facts = self.deduplicate_by_source_type(facts_with_embeddings)
        
        unique_tool = sum(1 for f in tool_facts if not f.is_redundant)
        unique_agent = sum(1 for f in agent_facts if not f.is_redundant)
        redundant_tool = sum(1 for f in tool_facts if f.is_redundant)
        redundant_agent = sum(1 for f in agent_facts if f.is_redundant)
        
        print(f"  Tool facts: {unique_tool} unique, {redundant_tool} redundant")
        print(f"  Agent facts: {unique_agent} unique, {redundant_agent} redundant")
        
        print("Clustering facts by topic...")
        all_facts_combined = tool_facts + agent_facts
        _, clusters = self.cluster_facts(all_facts_combined)
        print(f"  Found {len(clusters)} topic clusters")
        
        print("Computing groundedness...")
        groundedness = self.compute_groundedness(tool_facts, agent_facts)
        print(f"  Overall groundedness: {groundedness.overall_score:.2%}")
        print(f"  Grounded: {groundedness.grounded_facts}, Partial: {groundedness.partially_grounded_facts}, Ungrounded: {groundedness.ungrounded_facts}")
        
        print("Tracking fact sequences...")
        sequences = self.track_fact_sequence(all_facts_combined)
        
        results = {
            "run_id": data.get('run_id', ''),
            "task": data.get('task', ''),
            "analyzed_at": datetime.now().isoformat(),
            
            "summary": {
                "total_facts": len(all_facts),
                "unique_tool_facts": unique_tool,
                "unique_agent_facts": unique_agent,
                "redundant_tool_facts": redundant_tool,
                "redundant_agent_facts": redundant_agent,
                "topic_clusters": len(clusters),
                "groundedness_score": groundedness.overall_score,
                "grounded_facts": groundedness.grounded_facts,
                "partially_grounded_facts": groundedness.partially_grounded_facts,
                "ungrounded_facts": groundedness.ungrounded_facts,
                "hallucination_rate": groundedness.ungrounded_facts / max(1, groundedness.total_agent_facts)
            },
            
            "deduplication": {
                "tool_facts": [
                    {
                        "fact_id": f.fact_id,
                        "claim": f.claim,
                        "is_redundant": f.is_redundant
                    } for f in tool_facts
                ],
                "agent_facts": [
                    {
                        "fact_id": f.fact_id,
                        "claim": f.claim,
                        "is_redundant": f.is_redundant
                    } for f in agent_facts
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
                "partially_grounded_facts": groundedness.partially_grounded_facts,
                "ungrounded_facts": groundedness.ungrounded_facts,
                "fact_details": groundedness.fact_scores
            },
            
            "fact_sequences": sequences,
            
            "hallucinations": [
                fs for fs in groundedness.fact_scores 
                if fs['status'] == 'ungrounded'
            ]
        }
        
        if output_path:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n[OK] Analysis saved to: {output_path}")
        
        return results
    
    def print_report(self, results: Dict[str, Any]):
        """Print a human-readable report."""
        summary = results['summary']
        
        print("\n" + "="*60)
        print("HALLUCINATION ANALYSIS REPORT")
        print("="*60)
        
        if results['task']:
            print(f"\nTask: {results['task']}")
        if results['run_id']:
            print(f"Run ID: {results['run_id']}")
        
        print("\n--- FACT SUMMARY ---")
        print(f"Total facts extracted: {summary['total_facts']}")
        print(f"  Tool facts (ground truth): {summary['unique_tool_facts']} unique ({summary['redundant_tool_facts']} redundant)")
        print(f"  Agent facts (to verify): {summary['unique_agent_facts']} unique ({summary['redundant_agent_facts']} redundant)")
        
        print("\n--- TOPIC CLUSTERS ---")
        print(f"Number of topics: {summary['topic_clusters']}")
        for cluster in results['clusters'][:5]:  # Show first 5
            print(f"  Cluster {cluster['cluster_id']}: {cluster['tool_facts_count']} tool + {cluster['agent_facts_count']} agent facts")
            print(f"    Topic: {cluster['topic_summary'][:80]}...")
        
        print("\n--- GROUNDEDNESS ---")
        print(f"Overall groundedness score: {summary['groundedness_score']:.2%}")
        print(f"  Grounded facts: {summary['grounded_facts']}")
        print(f"  Partially grounded: {summary['partially_grounded_facts']}")
        print(f"  Ungrounded (potential hallucinations): {summary['ungrounded_facts']}")
        
        print("\n--- HALLUCINATION RATE ---")
        print(f"Hallucination rate: {summary['hallucination_rate']:.2%}")
        
        if results['hallucinations']:
            print("\n--- POTENTIAL HALLUCINATIONS ---")
            for h in results['hallucinations'][:5]:
                print(f"  [Score: {h['groundedness_score']:.2f}] {h['claim'][:80]}...")
        
        print("\n" + "="*60)


def main():
    """CLI entry point for standalone usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze hallucinations in fact tables')
    parser.add_argument('input', help='Input fact table JSON file')
    parser.add_argument('-o', '--output', help='Output analysis JSON file')
    parser.add_argument('-m', '--model', default=config.EMBEDDING_MODEL,
                       help=f'Embedding model (default: {config.EMBEDDING_MODEL})')
    parser.add_argument('-t', '--threshold', type=float, default=config.GROUNDEDNESS_THRESHOLD,
                       help=f'Groundedness threshold (default: {config.GROUNDEDNESS_THRESHOLD})')
    parser.add_argument('-s', '--similarity', type=float, default=config.SIMILARITY_THRESHOLD,
                       help=f'Similarity threshold (default: {config.SIMILARITY_THRESHOLD})')
    parser.add_argument('-c', '--clusters', type=int, default=None,
                       help='Number of topic clusters (auto if not specified)')
    
    args = parser.parse_args()
    
    if not args.output:
        args.output = args.input.replace('.json', '_analysis.json')
    
    metric = HallucinationMetric(
        embedding_model=args.model,
        groundedness_threshold=args.threshold,
        similarity_threshold=args.similarity,
        n_clusters=args.clusters
    )
    
    results = metric.analyze(args.input, args.output)
    metric.print_report(results)


if __name__ == '__main__':
    main()

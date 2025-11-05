"""
Reranker for RAG System
Supports Reciprocal Rank Fusion (RRF) and neural reranking for final ordering
"""

from typing import List, Dict, Optional, Union
from collections import defaultdict
import numpy as np

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    print("Warning: sentence-transformers not available for neural reranking. Install with: pip install sentence-transformers")


class Reranker:
    """Reranker class for final ordering of search results"""
    
    def __init__(self,
                 method: str = "rrf",
                 model_name: Optional[str] = None,
                 rrf_rank_constant: int = 60):
        """
        Initialize Reranker
        
        Args:
            method: Reranking method - "rrf" or "neural" (default: "rrf")
            model_name: Name of the cross-encoder model for neural reranking
                       Default: "cross-encoder/ms-marco-MiniLM-L-6-v2" (fast, lightweight)
                       Alternatives: "cross-encoder/ms-marco-MiniLM-L-12-v2" (better quality)
            rrf_rank_constant: RRF rank constant k (default: 60)
        """
        self.method = method.lower()
        self.rrf_rank_constant = rrf_rank_constant
        self.model = None
        self.model_name = model_name
        
        if self.method == "neural":
            if not CROSS_ENCODER_AVAILABLE:
                raise ImportError(
                    "sentence-transformers is required for neural reranking. "
                    "Install with: pip install sentence-transformers"
                )
            
            if model_name is None:
                model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
            
            print(f"Loading neural reranker model: {model_name}...")
            self.model = CrossEncoder(model_name)
            self.model_name = model_name
            print("Neural reranker initialized successfully")
        elif self.method == "rrf":
            print(f"Using Reciprocal Rank Fusion (RRF) with k={rrf_rank_constant}")
        else:
            raise ValueError(f"Unknown reranking method: {method}. Use 'rrf' or 'neural'")
    
    def reciprocal_rank_fusion(self, 
                               result_lists: List[List[Dict]], 
                               top_k: int = 10) -> List[Dict]:
        """
        Apply Reciprocal Rank Fusion (RRF) to combine multiple result lists
        
        Args:
            result_lists: List of result lists, each containing dictionaries with 'chunk_id'
            top_k: Number of results to return (default: 10)
            
        Returns:
            Reranked list of results
        """
        if not result_lists:
            return []
        
        # Create a dictionary to store RRF scores for each document
        rrf_scores = defaultdict(float)
        doc_map = {}  # Map chunk_id to full document
        
        # Process each result list
        for result_list in result_lists:
            for rank, result in enumerate(result_list, start=1):
                chunk_id = result.get('chunk_id')
                if chunk_id is None:
                    continue
                
                # RRF formula: score = 1 / (k + rank)
                rrf_score = 1.0 / (self.rrf_rank_constant + rank)
                rrf_scores[chunk_id] += rrf_score
                
                # Store document (use first occurrence if multiple)
                if chunk_id not in doc_map:
                    doc_map[chunk_id] = result.copy()
        
        # Sort by RRF score (descending)
        sorted_docs = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        # Build final results list
        results = []
        for chunk_id, rrf_score in sorted_docs:
            result = doc_map[chunk_id].copy()
            result['rrf_score'] = rrf_score
            result['score'] = rrf_score  # Use RRF score as main score
            results.append(result)
        
        return results
    
    def neural_rerank(self,
                     query: str,
                     results: List[Dict],
                     top_k: int = 10,
                     batch_size: int = 32) -> List[Dict]:
        """
        Rerank results using a neural cross-encoder model
        
        Args:
            query: Search query text
            results: List of search results to rerank
            top_k: Number of results to return (default: 10)
            batch_size: Batch size for model inference (default: 32)
            
        Returns:
            Reranked list of results with neural scores
        """
        if not self.model:
            raise ValueError("Neural reranker model not initialized")
        
        if not results:
            return []
        
        if not query or not query.strip():
            # If query is empty, return original results
            return results[:top_k]
        
        # Prepare query-document pairs
        pairs = []
        for result in results:
            # Get content from result
            content = result.get('content', '')
            if not content:
                # Try to get from other fields
                content = result.get('caption', '') or result.get('text', '')
            
            pairs.append([query, content])
        
        # Get scores from cross-encoder
        print(f"Reranking {len(pairs)} results with neural model...")
        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False
        )
        
        # Convert scores to list if numpy array
        if isinstance(scores, np.ndarray):
            scores = scores.tolist()
        
        # Add scores to results and sort
        scored_results = []
        for i, result in enumerate(results):
            scored_result = result.copy()
            scored_result['neural_score'] = float(scores[i])
            scored_result['score'] = float(scores[i])  # Use neural score as main score
            scored_results.append(scored_result)
        
        # Sort by neural score (descending)
        scored_results.sort(key=lambda x: x['neural_score'], reverse=True)
        
        return scored_results[:top_k]
    
    def rerank(self,
               query: str,
               results: Union[List[Dict], List[List[Dict]]],
               top_k: int = 10,
               batch_size: int = 32) -> List[Dict]:
        """
        Rerank results using the configured method
        
        Args:
            query: Search query text (required for neural reranking)
            results: Single list of results or list of result lists (for RRF)
            top_k: Number of results to return (default: 10)
            batch_size: Batch size for neural reranking (default: 32)
            
        Returns:
            Reranked list of results
        """
        if self.method == "rrf":
            # If results is a single list, wrap it
            if results and isinstance(results[0], dict):
                result_lists = [results]
            else:
                result_lists = results
            
            if not result_lists:
                return []
            
            return self.reciprocal_rank_fusion(result_lists, top_k=top_k)
        
        elif self.method == "neural":
            # Neural reranking expects a single list of results
            if results and isinstance(results[0], list):
                # If multiple lists provided, use first one
                results = results[0]
            
            if not results:
                return []
            
            return self.neural_rerank(query, results, top_k=top_k, batch_size=batch_size)
        
        else:
            raise ValueError(f"Unknown reranking method: {self.method}")
    
    def rerank_hybrid_results(self,
                              bm25_results: List[Dict],
                              vector_results: List[Dict],
                              query: str,
                              top_k: int = 10,
                              batch_size: int = 32) -> List[Dict]:
        """
        Rerank results from hybrid search (BM25 + vector)
        
        Args:
            bm25_results: BM25 search results
            vector_results: Vector search results
            query: Search query text
            top_k: Number of results to return (default: 10)
            batch_size: Batch size for neural reranking (default: 32)
            
        Returns:
            Reranked list of results
        """
        if self.method == "rrf":
            # Use RRF to combine BM25 and vector results
            return self.rerank(
                query=query,
                results=[bm25_results, vector_results],
                top_k=top_k,
                batch_size=batch_size
            )
        
        elif self.method == "neural":
            # Combine results and rerank with neural model
            # Merge results by chunk_id, keeping best scores
            combined = {}
            for result in bm25_results:
                chunk_id = result.get('chunk_id')
                if chunk_id is not None:
                    if chunk_id not in combined or result.get('score', 0) > combined[chunk_id].get('score', 0):
                        combined[chunk_id] = result.copy()
            
            for result in vector_results:
                chunk_id = result.get('chunk_id')
                if chunk_id is not None:
                    if chunk_id not in combined or result.get('score', 0) > combined[chunk_id].get('score', 0):
                        combined[chunk_id] = result.copy()
            
            # Convert to list and rerank
            combined_results = list(combined.values())
            return self.neural_rerank(query, combined_results, top_k=top_k, batch_size=batch_size)
        
        else:
            raise ValueError(f"Unknown reranking method: {self.method}")


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Rerank search results using RRF or neural reranking"
    )
    parser.add_argument(
        "query",
        help="Search query text"
    )
    parser.add_argument(
        "results_file",
        help="Path to JSON file with search results"
    )
    parser.add_argument(
        "-m", "--method",
        choices=["rrf", "neural"],
        default="rrf",
        help="Reranking method: rrf or neural (default: rrf)"
    )
    parser.add_argument(
        "--model",
        help="Cross-encoder model name for neural reranking (default: cross-encoder/ms-marco-MiniLM-L-6-v2)"
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=10,
        help="Number of results to return (default: 10)"
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF rank constant k (default: 60)"
    )
    parser.add_argument(
        "-b", "--batch-size",
        type=int,
        default=32,
        help="Batch size for neural reranking (default: 32)"
    )
    parser.add_argument(
        "-o", "--output",
        help="Path to output JSON file (default: prints to stdout)"
    )
    
    args = parser.parse_args()
    
    # Load results from JSON file
    import json
    with open(args.results_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Get results (handle different JSON structures)
    if isinstance(data, list):
        results = data
    elif isinstance(data, dict):
        results = data.get('results', data.get('chunks', []))
    else:
        print("Error: Invalid JSON format")
        return
    
    if not results:
        print("No results to rerank")
        return
    
    # Initialize reranker
    reranker = Reranker(
        method=args.method,
        model_name=args.model,
        rrf_rank_constant=args.rrf_k
    )
    
    # Rerank results
    reranked = reranker.rerank(
        query=args.query,
        results=results,
        top_k=args.top_k,
        batch_size=args.batch_size
    )
    
    # Output results
    if args.output:
        output_data = {
            "query": args.query,
            "method": args.method,
            "top_k": args.top_k,
            "results": reranked
        }
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"Reranked results saved to: {args.output}")
    else:
        print(f"\nReranked {len(reranked)} results using {args.method.upper()}:")
        print("=" * 80)
        for i, result in enumerate(reranked, 1):
            print(f"\n[{i}] Chunk ID: {result.get('chunk_id')} | "
                  f"Score: {result.get('score', 0):.4f}")
            content = result.get('content', '')
            if len(content) > 200:
                content = content[:200] + "..."
            print(f"    Content: {content}")


if __name__ == "__main__":
    main()


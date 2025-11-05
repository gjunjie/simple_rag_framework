"""
Retriever for RAG System
Supports hybrid search (BM25 + vector) for retrieving relevant chunks
"""

import argparse
import json
from typing import List, Dict, Optional
from elasticsearch_indexer import ElasticsearchIndexer
from embedding_generator import EmbeddingGenerator
from reranker import Reranker


class Retriever:
    """Retriever class for hybrid search in RAG system"""
    
    def __init__(self,
                 es_host: str = "localhost",
                 es_port: int = 9200,
                 es_scheme: str = "http",
                 es_username: Optional[str] = None,
                 es_password: Optional[str] = None,
                 embedding_model: str = "all-MiniLM-L6-v2",
                 rerank_method: Optional[str] = None,
                 rerank_model: Optional[str] = None,
                 rrf_rank_constant: int = 60):
        """
        Initialize Retriever
        
        Args:
            es_host: Elasticsearch host (default: localhost)
            es_port: Elasticsearch port (default: 9200)
            es_scheme: Connection scheme - http or https (default: http)
            es_username: Username for Elasticsearch authentication (optional)
            es_password: Password for Elasticsearch authentication (optional)
            embedding_model: Name of the embedding model (default: all-MiniLM-L6-v2)
            rerank_method: Reranking method - "rrf" or "neural" (default: None, no reranking)
            rerank_model: Cross-encoder model name for neural reranking (optional)
            rrf_rank_constant: RRF rank constant k (default: 60)
        """
        self.indexer = ElasticsearchIndexer(
            host=es_host,
            port=es_port,
            scheme=es_scheme,
            username=es_username,
            password=es_password
        )
        
        print(f"Loading embedding model: {embedding_model}...")
        self.embedding_generator = EmbeddingGenerator(model_name=embedding_model)
        
        # Initialize reranker if method is specified
        self.reranker = None
        if rerank_method:
            self.reranker = Reranker(
                method=rerank_method,
                model_name=rerank_model,
                rrf_rank_constant=rrf_rank_constant
            )
        
        print("Retriever initialized successfully")
    
    def retrieve(self,
                 query: str,
                 index_name: str = "rag_chunks",
                 top_k: int = 10,
                 search_type: str = "hybrid",
                 bm25_weight: float = 0.5,
                 vector_weight: float = 0.5,
                 use_rrf: bool = True,
                 rerank_top_k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve relevant chunks using hybrid search
        
        Args:
            query: Search query text
            index_name: Name of the Elasticsearch index (default: rag_chunks)
            top_k: Number of results to return (default: 10)
            search_type: Type of search - "hybrid", "bm25", or "vector" (default: hybrid)
            bm25_weight: Weight for BM25 scores (0.0-1.0, default: 0.5)
            vector_weight: Weight for vector similarity scores (0.0-1.0, default: 0.5)
            use_rrf: Whether to use Reciprocal Rank Fusion in Elasticsearch (default: True)
            rerank_top_k: Number of candidates for reranking (default: None, use top_k * 2)
            
        Returns:
            List of search results with scores
        """
        if not query or not query.strip():
            print("Error: Query cannot be empty")
            return []
        
        # Generate query embedding
        print(f"Generating embedding for query: '{query}'")
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        if search_type == "hybrid":
            print(f"Performing hybrid search (BM25 + vector) with weights: BM25={bm25_weight}, Vector={vector_weight}")
            # Get more candidates for reranking if reranker is enabled
            initial_top_k = (rerank_top_k or top_k * 2) if self.reranker else top_k
            results = self.indexer.hybrid_search(
                query_text=query,
                query_embedding=query_embedding,
                index_name=index_name,
                top_k=initial_top_k,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight,
                use_rrf=use_rrf
            )
        elif search_type == "bm25":
            print(f"Performing BM25 (keyword) search only")
            # Get more candidates for reranking if reranker is enabled
            initial_top_k = (rerank_top_k or top_k * 2) if self.reranker else top_k
            # BM25 only search
            try:
                response = self.indexer.client.search(
                    index=index_name,
                    query={
                        "match": {
                            "content": query
                        }
                    },
                    size=initial_top_k,
                    _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                )
            except Exception:
                # Fallback for older API
                response = self.indexer.client.search(
                    index=index_name,
                    body={
                        "query": {
                            "match": {
                                "content": query
                            }
                        },
                        "size": initial_top_k
                    },
                    _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                )
            
            results = []
            for hit in response["hits"]["hits"]:
                result = hit["_source"]
                result["score"] = hit["_score"]
                results.append(result)
        elif search_type == "vector":
            print(f"Performing vector (semantic) search only")
            # Get more candidates for reranking if reranker is enabled
            initial_top_k = (rerank_top_k or top_k * 2) if self.reranker else top_k
            results = self.indexer.search(
                query_embedding=query_embedding,
                index_name=index_name,
                top_k=initial_top_k
            )
        else:
            print(f"Error: Unknown search type '{search_type}'. Use 'hybrid', 'bm25', or 'vector'")
            return []
        
        # Apply reranking if enabled
        if self.reranker and results:
            print(f"Reranking {len(results)} results using {self.reranker.method.upper()}...")
            results = self.reranker.rerank(
                query=query,
                results=results,
                top_k=top_k
            )
            print(f"Reranked to {len(results)} results")
        
        print(f"Found {len(results)} results")
        return results
    
    def format_results(self, results: List[Dict], show_scores: bool = True) -> str:
        """
        Format search results for display
        
        Args:
            results: List of search results
            show_scores: Whether to show scores (default: True)
            
        Returns:
            Formatted string with results
        """
        if not results:
            return "No results found."
        
        output = []
        output.append(f"Found {len(results)} results:\n")
        output.append("=" * 80)
        
        for i, result in enumerate(results, 1):
            output.append(f"\n[{i}] Chunk ID: {result.get('chunk_id')} | "
                         f"Type: {result.get('type')} | "
                         f"Page: {result.get('page')}")
            
            if show_scores:
                score = result.get('score', 0.0)
                output.append(f"    Score: {score:.4f}")
                
                # Show individual scores if available (from manual score combination)
                if 'bm25_score' in result and 'vector_score' in result:
                    output.append(f"    BM25 Score: {result['bm25_score']:.4f}, "
                                 f"Vector Score: {result['vector_score']:.4f}")
            
            content = result.get('content', '')
            if len(content) > 300:
                content = content[:300] + "..."
            output.append(f"    Content: {content}")
            
            # Show metadata if available
            metadata = result.get('metadata', {})
            if metadata:
                output.append(f"    Metadata: {metadata}")
        
        output.append("\n" + "=" * 80)
        return "\n".join(output)


def query_to_json(
    query: str,
    index_name: str = "rag_chunks",
    top_k: int = 10,
    rerank_method: Optional[str] = None,
    es_host: str = "localhost",
    es_port: int = 9200,
    es_scheme: str = "http",
    es_username: Optional[str] = None,
    es_password: Optional[str] = None,
    embedding_model: str = "all-MiniLM-L6-v2",
    search_type: str = "hybrid",
    rrf_rank_constant: int = 60,
    indent: int = 2,
    ensure_ascii: bool = False
) -> str:
    """
    Query the RAG system and return chunks as JSON
    
    Args:
        query: Search query text
        index_name: Elasticsearch index name (default: rag_chunks)
        top_k: Number of results to return (default: 10)
        rerank_method: Reranking method - "rrf" or "neural" (default: None)
        es_host: Elasticsearch host (default: localhost)
        es_port: Elasticsearch port (default: 9200)
        es_scheme: Connection scheme - http or https (default: http)
        es_username: Username for Elasticsearch authentication (optional)
        es_password: Password for Elasticsearch authentication (optional)
        embedding_model: Name of the embedding model (default: all-MiniLM-L6-v2)
        search_type: Type of search - "hybrid", "bm25", or "vector" (default: hybrid)
        rrf_rank_constant: RRF rank constant k (default: 60)
        indent: JSON indentation level (default: 2)
        ensure_ascii: Whether to ensure ASCII-only output (default: False)
        
    Returns:
        JSON string containing the query and retrieved chunks
        
    Example:
        >>> result = query_to_json("dialog systems", top_k=5, rerank_method="rrf")
        >>> print(result)
    """
    try:
        # Initialize retriever
        retriever = Retriever(
            es_host=es_host,
            es_port=es_port,
            es_scheme=es_scheme,
            es_username=es_username,
            es_password=es_password,
            embedding_model=embedding_model,
            rerank_method=rerank_method,
            rerank_model=None,
            rrf_rank_constant=rrf_rank_constant
        )
        
        # Perform retrieval
        results = retriever.retrieve(
            query=query,
            index_name=index_name,
            top_k=top_k,
            search_type=search_type,
            use_rrf=True,
            rerank_top_k=None
        )
        
        # Format results as JSON
        output = {
            "query": query,
            "index_name": index_name,
            "top_k": top_k,
            "search_type": search_type,
            "rerank_method": rerank_method,
            "num_results": len(results),
            "chunks": results
        }
        
        return json.dumps(output, indent=indent, ensure_ascii=ensure_ascii)
        
    except Exception as e:
        error_output = {
            "error": str(e),
            "query": query,
            "index_name": index_name
        }
        return json.dumps(error_output, indent=indent, ensure_ascii=ensure_ascii)


def main():
    """Main function for command-line usage"""
    parser = argparse.ArgumentParser(
        description="Retrieve relevant chunks using hybrid search (BM25 + vector)"
    )
    parser.add_argument(
        "query",
        help="Search query text"
    )
    parser.add_argument(
        "-i", "--index",
        default="rag_chunks",
        help="Elasticsearch index name (default: rag_chunks)"
    )
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=10,
        help="Number of results to return (default: 10)"
    )
    parser.add_argument(
        "-t", "--search-type",
        choices=["hybrid", "bm25", "vector"],
        default="hybrid",
        help="Type of search: hybrid (BM25 + vector), bm25 (keyword only), or vector (semantic only) (default: hybrid)"
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=0.5,
        help="Weight for BM25 scores in hybrid search (0.0-1.0, default: 0.5)"
    )
    parser.add_argument(
        "--vector-weight",
        type=float,
        default=0.5,
        help="Weight for vector scores in hybrid search (0.0-1.0, default: 0.5)"
    )
    parser.add_argument(
        "--no-rrf",
        action="store_true",
        help="Disable Reciprocal Rank Fusion in Elasticsearch (use manual score combination instead)"
    )
    parser.add_argument(
        "--rerank",
        choices=["rrf", "neural"],
        help="Enable reranking: rrf or neural (default: disabled)"
    )
    parser.add_argument(
        "--rerank-model",
        help="Cross-encoder model name for neural reranking (default: cross-encoder/ms-marco-MiniLM-L-6-v2)"
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF rank constant k (default: 60)"
    )
    parser.add_argument(
        "--rerank-top-k",
        type=int,
        help="Number of candidates for reranking (default: top_k * 2)"
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Embedding model name (default: all-MiniLM-L6-v2)"
    )
    parser.add_argument(
        "--es-host",
        default="localhost",
        help="Elasticsearch host (default: localhost)"
    )
    parser.add_argument(
        "--es-port",
        type=int,
        default=9200,
        help="Elasticsearch port (default: 9200)"
    )
    parser.add_argument(
        "--es-scheme",
        default="http",
        choices=["http", "https"],
        help="Connection scheme (default: http)"
    )
    parser.add_argument(
        "--es-username",
        help="Elasticsearch username (optional)"
    )
    parser.add_argument(
        "--es-password",
        help="Elasticsearch password (optional)"
    )
    parser.add_argument(
        "--no-scores",
        action="store_true",
        help="Hide scores in output"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output JSON file path (default: results.json)"
    )
    
    args = parser.parse_args()
    
    # Initialize retriever
    try:
        retriever = Retriever(
            es_host=args.es_host,
            es_port=args.es_port,
            es_scheme=args.es_scheme,
            es_username=args.es_username,
            es_password=args.es_password,
            embedding_model=args.embedding_model,
            rerank_method=args.rerank,
            rerank_model=getattr(args, 'rerank_model', None),
            rrf_rank_constant=getattr(args, 'rrf_k', 60)
        )
    except Exception as e:
        print(f"Error initializing retriever: {e}")
        return
    
    # Perform retrieval
    try:
        results = retriever.retrieve(
            query=args.query,
            index_name=args.index,
            top_k=args.top_k,
            search_type=args.search_type,
            bm25_weight=args.bm25_weight,
            vector_weight=args.vector_weight,
            use_rrf=not args.no_rrf,
            rerank_top_k=getattr(args, 'rerank_top_k', None)
        )
        
        # Display results
        output = retriever.format_results(results, show_scores=not args.no_scores)
        print(output)
        
        # Write results to JSON file
        output_file = args.output or "results.json"
        json_output = {
            "query": args.query,
            "index_name": args.index,
            "top_k": args.top_k,
            "search_type": args.search_type,
            "bm25_weight": args.bm25_weight,
            "vector_weight": args.vector_weight,
            "use_rrf": not args.no_rrf,
            "rerank_method": args.rerank,
            "rrf_rank_constant": getattr(args, 'rrf_k', 60),
            "num_results": len(results),
            "chunks": results
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(json_output, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {output_file}")
        
    except Exception as e:
        print(f"Error during retrieval: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


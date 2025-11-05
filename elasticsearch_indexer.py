"""
Elasticsearch Indexer for RAG System
Indexes content chunks with embeddings into Elasticsearch for vector search
"""

import json
import os
from typing import List, Dict, Optional
from datetime import datetime, timezone

try:
    from elasticsearch import Elasticsearch
    from elasticsearch.helpers import bulk
    ELASTICSEARCH_AVAILABLE = True
except ImportError:
    ELASTICSEARCH_AVAILABLE = False
    print("Warning: elasticsearch not available. Install with: pip install elasticsearch")


class ElasticsearchIndexer:
    def __init__(self, 
                 host: str = "localhost",
                 port: int = 9200,
                 scheme: str = "http",
                 username: Optional[str] = None,
                 password: Optional[str] = None,
                 verify_certs: bool = False,
                 ssl_show_warn: bool = False):
        """
        Initialize Elasticsearch Indexer
        
        Args:
            host: Elasticsearch host (default: localhost)
            port: Elasticsearch port (default: 9200)
            scheme: Connection scheme - http or https (default: http)
            username: Username for authentication (optional)
            password: Password for authentication (optional)
            verify_certs: Whether to verify SSL certificates (default: False)
            ssl_show_warn: Whether to show SSL warnings (default: False)
        """
        if not ELASTICSEARCH_AVAILABLE:
            raise ImportError(
                "elasticsearch is required. Install with: pip install elasticsearch"
            )
        
        # Build Elasticsearch client configuration
        es_config = {
            "hosts": [f"{scheme}://{host}:{port}"],
            "verify_certs": verify_certs,
            "ssl_show_warn": ssl_show_warn
        }
        
        if username and password:
            es_config["basic_auth"] = (username, password)
        
        print(f"Connecting to Elasticsearch at {scheme}://{host}:{port}...")
        self.client = Elasticsearch(**es_config)
        
        # Test connection
        try:
            info = self.client.info()
            print(f"✓ Connected to Elasticsearch cluster: {info['cluster_name']}")
            print(f"  Version: {info['version']['number']}")
        except Exception as e:
            print(f"Warning: Could not connect to Elasticsearch: {e}")
            print("  Make sure Elasticsearch is running and accessible")
    
    def create_index(self, 
                     index_name: str,
                     embedding_dim: int = 384,
                     delete_existing: bool = False) -> bool:
        """
        Create an Elasticsearch index with proper mappings for vector search
        
        Args:
            index_name: Name of the index to create
            embedding_dim: Dimension of embedding vectors (default: 384)
            delete_existing: Whether to delete existing index if it exists (default: False)
            
        Returns:
            True if index was created successfully, False otherwise
        """
        # Check if index exists
        if self.client.indices.exists(index=index_name):
            if delete_existing:
                print(f"Deleting existing index: {index_name}")
                self.client.indices.delete(index=index_name)
            else:
                print(f"Index '{index_name}' already exists. Use delete_existing=True to recreate it.")
                return True
        
        # Define index mapping with dense vector field for embeddings
        mapping = {
            "mappings": {
                "properties": {
                    "chunk_id": {
                        "type": "integer"
                    },
                    "type": {
                        "type": "keyword"
                    },
                    "page": {
                        "type": "integer"
                    },
                    "content": {
                        "type": "text",
                        "analyzer": "standard",
                        "fields": {
                            "keyword": {
                                "type": "keyword"
                            }
                        }
                    },
                    "embedding": {
                        "type": "dense_vector",
                        "dims": embedding_dim,
                        "index": True,
                        "similarity": "cosine"
                    },
                    "embedding_model": {
                        "type": "keyword"
                    },
                    "embedding_dim": {
                        "type": "integer"
                    },
                    "metadata": {
                        "type": "object",
                        "enabled": True
                    },
                    "document_info": {
                        "type": "object",
                        "enabled": True
                    },
                    "indexed_at": {
                        "type": "date"
                    }
                }
            },
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0
            }
        }
        
        try:
            print(f"Creating index: {index_name}")
            # Elasticsearch 8.x compatible API - pass mappings and settings separately
            self.client.indices.create(
                index=index_name,
                mappings=mapping["mappings"],
                settings=mapping["settings"]
            )
            print(f"✓ Index '{index_name}' created successfully")
            return True
        except Exception as e:
            # Fallback for older API versions
            try:
                self.client.indices.create(index=index_name, body=mapping)
                print(f"✓ Index '{index_name}' created successfully")
                return True
            except Exception:
                print(f"Error creating index: {e}")
                return False
    
    def prepare_chunk_for_indexing(self, chunk: Dict, document_info: Optional[Dict] = None) -> Dict:
        """
        Prepare a chunk document for indexing in Elasticsearch
        
        Args:
            chunk: Chunk dictionary with content and embedding
            document_info: Optional document metadata
            
        Returns:
            Document dictionary ready for indexing
        """
        doc = {
            "chunk_id": chunk.get("chunk_id", 0),
            "type": chunk.get("type", "unknown"),
            "page": chunk.get("page", 0),
            "embedding": chunk.get("embedding", []),
            "embedding_model": chunk.get("embedding_model", "unknown"),
            "embedding_dim": chunk.get("embedding_dim", len(chunk.get("embedding", []))),
            "metadata": chunk.get("metadata", {}),
            "indexed_at": datetime.now(timezone.utc).isoformat()
        }
        
        # Add content based on chunk type
        if chunk.get("type") == "text":
            doc["content"] = chunk.get("content", "")
        elif chunk.get("type") == "table":
            # For tables, create a text representation
            headers = chunk.get("headers", [])
            rows = chunk.get("rows", [])
            table_text = f"Table headers: {' | '.join(str(h) for h in headers)}"
            if rows:
                table_text += f"\nRows: {len(rows)} rows"
                # Include first few rows as text
                for i, row in enumerate(rows[:3]):
                    if isinstance(row, list):
                        table_text += f"\nRow {i+1}: {' | '.join(str(cell) for cell in row)}"
            doc["content"] = table_text
        elif chunk.get("type") == "image":
            doc["content"] = chunk.get("caption", "")
            doc["image_path"] = chunk.get("image_path", "")
        
        # Add document info if provided
        if document_info:
            doc["document_info"] = {
                "source_file": document_info.get("source_file", ""),
                "total_pages": document_info.get("total_pages", 0),
                "total_chunks": document_info.get("total_chunks", 0)
            }
        
        return doc
    
    def index_chunks(self, 
                     chunks: List[Dict],
                     index_name: str,
                     document_info: Optional[Dict] = None,
                     batch_size: int = 100) -> int:
        """
        Index chunks into Elasticsearch
        
        Args:
            chunks: List of chunk dictionaries with embeddings
            index_name: Name of the Elasticsearch index
            document_info: Optional document metadata
            batch_size: Number of documents to index per batch (default: 100)
            
        Returns:
            Number of successfully indexed chunks
        """
        if not chunks:
            print("No chunks to index")
            return 0
        
        # Check if index exists
        if not self.client.indices.exists(index=index_name):
            print(f"Index '{index_name}' does not exist. Creating it...")
            # Get embedding dimension from first chunk
            embedding_dim = chunks[0].get("embedding_dim", len(chunks[0].get("embedding", [])))
            if embedding_dim == 0:
                embedding_dim = 384  # Default
            self.create_index(index_name, embedding_dim=embedding_dim)
        
        print(f"Indexing {len(chunks)} chunks into '{index_name}'...")
        
        # Prepare documents for bulk indexing
        actions = []
        for chunk in chunks:
            # Skip chunks without embeddings
            if not chunk.get("embedding"):
                print(f"Warning: Chunk {chunk.get('chunk_id', 'unknown')} has no embedding, skipping...")
                continue
            
            doc = self.prepare_chunk_for_indexing(chunk, document_info)
            action = {
                "_index": index_name,
                "_id": doc["chunk_id"],  # Use chunk_id as document ID
                "_source": doc
            }
            actions.append(action)
        
        # Bulk index documents
        indexed_count = 0
        try:
            for i in range(0, len(actions), batch_size):
                batch = actions[i:i + batch_size]
                success, failed = bulk(self.client, batch, raise_on_error=False)
                indexed_count += success
                
                if failed:
                    print(f"Warning: {len(failed)} documents failed to index in this batch")
                
                if (i + batch_size) < len(actions):
                    print(f"  Indexed {i + batch_size}/{len(actions)} chunks...", end="\r")
            
            print(f"\n✓ Successfully indexed {indexed_count}/{len(actions)} chunks")
            
            # Refresh index to make documents searchable immediately
            self.client.indices.refresh(index=index_name)
            
        except Exception as e:
            print(f"Error during bulk indexing: {e}")
        
        return indexed_count
    
    def index_from_json(self, 
                       json_file: str,
                       index_name: str,
                       delete_existing_index: bool = False) -> int:
        """
        Load chunks from JSON file and index them into Elasticsearch
        
        Args:
            json_file: Path to JSON file with chunks and embeddings
            index_name: Name of the Elasticsearch index
            delete_existing_index: Whether to delete existing index (default: False)
            
        Returns:
            Number of successfully indexed chunks
        """
        # Load JSON file
        print(f"Loading chunks from: {json_file}")
        if not os.path.exists(json_file):
            print(f"Error: File not found: {json_file}")
            return 0
        
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        chunks = data.get("chunks", [])
        document_info = data.get("document_info", {})
        
        if not chunks:
            print("No chunks found in file")
            return 0
        
        # Check if chunks have embeddings
        chunks_with_embeddings = [c for c in chunks if c.get("embedding")]
        if len(chunks_with_embeddings) < len(chunks):
            print(f"Warning: Only {len(chunks_with_embeddings)}/{len(chunks)} chunks have embeddings")
        
        # Get embedding dimension from document info or first chunk
        embedding_dim = document_info.get("embedding_dim")
        if not embedding_dim and chunks_with_embeddings:
            embedding_dim = len(chunks_with_embeddings[0].get("embedding", []))
        if not embedding_dim:
            embedding_dim = 384  # Default
        
        # Create index if needed
        if delete_existing_index or not self.client.indices.exists(index=index_name):
            self.create_index(index_name, embedding_dim=embedding_dim, delete_existing=delete_existing_index)
        
        # Index chunks
        indexed_count = self.index_chunks(chunks_with_embeddings, index_name, document_info)
        
        return indexed_count
    
    def search(self, 
               query_embedding: List[float],
               index_name: str,
               top_k: int = 10,
               query_text: Optional[str] = None) -> List[Dict]:
        """
        Search for similar chunks using vector similarity
        
        Args:
            query_embedding: Query embedding vector
            index_name: Name of the Elasticsearch index
            top_k: Number of results to return (default: 10)
            query_text: Optional text query for hybrid search (default: None)
            
        Returns:
            List of search results with scores
        """
        if not self.client.indices.exists(index=index_name):
            print(f"Error: Index '{index_name}' does not exist")
            return []
        
        # Build search query - use knn for Elasticsearch 8.x
        try:
            if query_text:
                # Hybrid search: combine knn vector search with BM25 text search
                # Elasticsearch 8.x uses RRF (Reciprocal Rank Fusion) by default
                response = self.client.search(
                    index=index_name,
                    knn={
                        "field": "embedding",
                        "query_vector": query_embedding,
                        "k": top_k,
                        "num_candidates": top_k * 10
                    },
                    query={
                        "match": {
                            "content": {
                                "query": query_text,
                                "boost": 1.0  # BM25 boost
                            }
                        }
                    },
                    size=top_k,
                    _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                )
            else:
                # Pure vector search using knn
                response = self.client.search(
                    index=index_name,
                    knn={
                        "field": "embedding",
                        "query_vector": query_embedding,
                        "k": top_k,
                        "num_candidates": top_k * 10
                    },
                    size=top_k,
                    _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                )
            
            results = []
            for hit in response["hits"]["hits"]:
                result = hit["_source"]
                result["score"] = hit["_score"]
                results.append(result)
            
            return results
            
        except Exception as e:
            # Fallback: try script_score approach for older Elasticsearch versions
            try:
                query = {
                    "script_score": {
                        "query": {"match_all": {}},
                        "script": {
                            "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
                            "params": {"query_vector": query_embedding}
                        }
                    }
                }
                if query_text:
                    query = {
                        "bool": {
                            "should": [
                                query,
                                {"match": {"content": query_text}}
                            ]
                        }
                    }
                
                response = self.client.search(
                    index=index_name,
                    body={"query": query, "size": top_k},
                    _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                )
                
                results = []
                for hit in response["hits"]["hits"]:
                    result = hit["_source"]
                    result["score"] = hit["_score"]
                    results.append(result)
                
                return results
            except Exception as e2:
                print(f"Error during search: {e2}")
                return []
    
    def hybrid_search(self,
                     query_text: str,
                     query_embedding: List[float],
                     index_name: str,
                     top_k: int = 10,
                     bm25_weight: float = 0.5,
                     vector_weight: float = 0.5,
                     use_rrf: bool = True,
                     rrf_rank_constant: int = 60) -> List[Dict]:
        """
        Hybrid search combining BM25 (keyword) and vector (semantic) search
        
        Args:
            query_text: Text query for BM25 search
            query_embedding: Query embedding vector for semantic search
            index_name: Name of the Elasticsearch index
            top_k: Number of results to return (default: 10)
            bm25_weight: Weight for BM25 scores (0.0-1.0, default: 0.5)
            vector_weight: Weight for vector similarity scores (0.0-1.0, default: 0.5)
            use_rrf: Whether to use Reciprocal Rank Fusion (default: True)
            rrf_rank_constant: RRF rank constant k (default: 60)
            
        Returns:
            List of search results with combined scores
        """
        if not self.client.indices.exists(index=index_name):
            print(f"Error: Index '{index_name}' does not exist")
            return []
        
        if not query_text or not query_text.strip():
            raise ValueError("query_text is required for hybrid search")
        
        if not query_embedding:
            raise ValueError("query_embedding is required for hybrid search")
        
        # Normalize weights
        total_weight = bm25_weight + vector_weight
        if total_weight > 0:
            bm25_weight = bm25_weight / total_weight
            vector_weight = vector_weight / total_weight
        
        try:
            if use_rrf:
                # Use RRF (Reciprocal Rank Fusion) - recommended for Elasticsearch 8.x
                # RRF combines results from both searches without needing score normalization
                response = self.client.search(
                    index=index_name,
                    knn={
                        "field": "embedding",
                        "query_vector": query_embedding,
                        "k": top_k,
                        "num_candidates": top_k * 10,
                        "boost": vector_weight
                    },
                    query={
                        "match": {
                            "content": {
                                "query": query_text,
                                "boost": bm25_weight
                            }
                        }
                    },
                    size=top_k,
                    rank={
                        "rrf": {
                            "rank_constant": rrf_rank_constant
                        }
                    },
                    _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                )
            else:
                # Manual score combination: run both searches and combine scores
                # BM25 search (pure text search)
                try:
                    bm25_response = self.client.search(
                        index=index_name,
                        query={
                            "match": {
                                "content": query_text
                            }
                        },
                        size=top_k * 2,  # Get more candidates for better merging
                        _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                    )
                except Exception:
                    # Fallback for older API
                    bm25_response = self.client.search(
                        index=index_name,
                        body={
                            "query": {
                                "match": {
                                    "content": query_text
                                }
                            },
                            "size": top_k * 2
                        },
                        _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                    )
                
                # Vector search (pure vector search)
                try:
                    vector_response = self.client.search(
                        index=index_name,
                        knn={
                            "field": "embedding",
                            "query_vector": query_embedding,
                            "k": top_k * 2,
                            "num_candidates": top_k * 10
                        },
                        size=top_k * 2,
                        _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                    )
                except Exception:
                    # Fallback for older API
                    vector_response = self.client.search(
                        index=index_name,
                        body={
                            "query": {
                                "script_score": {
                                    "query": {"match_all": {}},
                                    "script": {
                                        "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
                                        "params": {"query_vector": query_embedding}
                                    }
                                }
                            },
                            "size": top_k * 2
                        },
                        _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                    )
                
                # Combine results by document ID
                bm25_scores = {}
                bm25_docs = {}
                for hit in bm25_response["hits"]["hits"]:
                    doc_id = hit["_source"]["chunk_id"]
                    bm25_scores[doc_id] = hit["_score"]
                    bm25_docs[doc_id] = hit["_source"]
                
                vector_scores = {}
                vector_docs = {}
                for hit in vector_response["hits"]["hits"]:
                    doc_id = hit["_source"]["chunk_id"]
                    vector_scores[doc_id] = hit["_score"]
                    vector_docs[doc_id] = hit["_source"]
                
                # Normalize scores
                bm25_max = max(bm25_scores.values()) if bm25_scores else 1.0
                vector_max = max(vector_scores.values()) if vector_scores else 1.0
                
                combined_scores = {}
                combined_docs = {}
                
                # Combine scores from both searches
                all_doc_ids = set(bm25_scores.keys()) | set(vector_scores.keys())
                
                for doc_id in all_doc_ids:
                    bm25_score = (bm25_scores.get(doc_id, 0.0) / bm25_max) if bm25_max > 0 else 0.0
                    vector_score = (vector_scores.get(doc_id, 0.0) / vector_max) if vector_max > 0 else 0.0
                    
                    combined_score = (bm25_weight * bm25_score) + (vector_weight * vector_score)
                    combined_scores[doc_id] = combined_score
                    
                    # Get document from whichever search found it (prefer BM25 if both found it)
                    if doc_id in bm25_docs:
                        combined_docs[doc_id] = bm25_docs[doc_id]
                    elif doc_id in vector_docs:
                        combined_docs[doc_id] = vector_docs[doc_id]
                
                # Sort by combined score and return top_k
                sorted_results = sorted(
                    combined_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:top_k]
                
                results = []
                for doc_id, score in sorted_results:
                    result = combined_docs[doc_id].copy()
                    result["score"] = score
                    result["bm25_score"] = bm25_scores.get(doc_id, 0.0)
                    result["vector_score"] = vector_scores.get(doc_id, 0.0)
                    results.append(result)
                
                return results
            
            # Process RRF results
            results = []
            for hit in response["hits"]["hits"]:
                result = hit["_source"]
                result["score"] = hit["_score"]
                results.append(result)
            
            return results
            
        except Exception as e:
            # Fallback for older Elasticsearch versions
            try:
                # Use script_score for vector similarity
                vector_query = {
                    "script_score": {
                        "query": {"match_all": {}},
                        "script": {
                            "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
                            "params": {"query_vector": query_embedding}
                        }
                    }
                }
                
                # Combine with BM25
                hybrid_query = {
                    "bool": {
                        "should": [
                            {
                                "match": {
                                    "content": {
                                        "query": query_text,
                                        "boost": bm25_weight
                                    }
                                }
                            },
                            {
                                "script_score": {
                                    "query": {"match_all": {}},
                                    "script": {
                                        "source": "(cosineSimilarity(params.query_vector, 'embedding') + 1.0) * params.weight",
                                        "params": {
                                            "query_vector": query_embedding,
                                            "weight": vector_weight
                                        }
                                    }
                                }
                            }
                        ]
                    }
                }
                
                response = self.client.search(
                    index=index_name,
                    body={"query": hybrid_query, "size": top_k},
                    _source=["chunk_id", "type", "page", "content", "metadata", "document_info"]
                )
                
                results = []
                for hit in response["hits"]["hits"]:
                    result = hit["_source"]
                    result["score"] = hit["_score"]
                    results.append(result)
                
                return results
            except Exception as e2:
                print(f"Error during hybrid search: {e2}")
                return []
    
    def get_index_stats(self, index_name: str) -> Dict:
        """
        Get statistics about an index
        
        Args:
            index_name: Name of the Elasticsearch index
            
        Returns:
            Dictionary with index statistics
        """
        if not self.client.indices.exists(index=index_name):
            return {"error": f"Index '{index_name}' does not exist"}
        
        try:
            stats = self.client.count(index=index_name)
            return {
                "document_count": stats["count"],
                "index_name": index_name
            }
        except Exception as e:
            return {"error": str(e)}


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Index content chunks with embeddings into Elasticsearch"
    )
    parser.add_argument(
        "json_file",
        help="Path to JSON file with chunks and embeddings"
    )
    parser.add_argument(
        "-i", "--index",
        default="rag_chunks",
        help="Elasticsearch index name (default: rag_chunks)"
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="Elasticsearch host (default: localhost)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9200,
        help="Elasticsearch port (default: 9200)"
    )
    parser.add_argument(
        "--scheme",
        default="http",
        choices=["http", "https"],
        help="Connection scheme (default: http)"
    )
    parser.add_argument(
        "--username",
        help="Elasticsearch username (optional)"
    )
    parser.add_argument(
        "--password",
        help="Elasticsearch password (optional)"
    )
    parser.add_argument(
        "--delete-existing",
        action="store_true",
        help="Delete existing index if it exists"
    )
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.json_file):
        print(f"Error: Input file not found: {args.json_file}")
        return
    
    # Initialize indexer
    indexer = ElasticsearchIndexer(
        host=args.host,
        port=args.port,
        scheme=args.scheme,
        username=args.username,
        password=args.password
    )
    
    # Index chunks
    indexed_count = indexer.index_from_json(
        args.json_file,
        args.index,
        delete_existing_index=args.delete_existing
    )
    
    if indexed_count > 0:
        # Get index stats
        stats = indexer.get_index_stats(args.index)
        print(f"\n✓ Indexing completed!")
        print(f"  Index: {args.index}")
        print(f"  Documents indexed: {indexed_count}")
        print(f"  Total documents in index: {stats.get('document_count', 'unknown')}")
    else:
        print("\n✗ No chunks were indexed")


if __name__ == "__main__":
    main()


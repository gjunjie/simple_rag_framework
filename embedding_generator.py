"""
Embedding Generator for RAG System
Generates vector embeddings for text chunks, table summaries, and image captions
"""

import json
import os
from typing import List, Dict, Optional

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not available. Install with: pip install sentence-transformers")


class EmbeddingGenerator:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize Embedding Generator
        
        Args:
            model_name: Name of the sentence-transformers model to use
                       Default: "all-MiniLM-L6-v2" (fast, lightweight, 384 dimensions)
                       Alternatives: "all-mpnet-base-v2" (better quality, 768 dimensions)
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required. Install with: pip install sentence-transformers"
            )
        
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
    
    def generate_table_summary(self, table: Dict) -> str:
        """
        Generate a text summary from table data for embedding
        
        Args:
            table: Table dictionary with headers and rows
            
        Returns:
            Text summary of the table
        """
        headers = table.get("headers", [])
        rows = table.get("rows", [])
        
        # Create summary text
        summary_parts = []
        
        # Add headers
        if headers:
            header_text = " | ".join(str(h) for h in headers if h)
            summary_parts.append(f"Table headers: {header_text}")
        
        # Add first few rows as examples (limit to avoid too long summaries)
        if rows:
            num_example_rows = min(5, len(rows))
            example_rows = rows[:num_example_rows]
            
            for i, row in enumerate(example_rows):
                if isinstance(row, list):
                    row_text = " | ".join(str(cell) for cell in row if cell)
                    summary_parts.append(f"Row {i+1}: {row_text}")
                else:
                    summary_parts.append(f"Row {i+1}: {str(row)}")
            
            if len(rows) > num_example_rows:
                summary_parts.append(f"... and {len(rows) - num_example_rows} more rows")
        
        # Add metadata if available
        metadata = table.get("metadata", {})
        if metadata:
            num_rows = metadata.get("num_rows", len(rows))
            num_cols = metadata.get("num_cols", len(headers))
            summary_parts.append(f"Table has {num_rows} rows and {num_cols} columns")
        
        return " ".join(summary_parts)
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for a text string
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding vector
        """
        if not text or not text.strip():
            # Return zero vector if text is empty
            return [0.0] * self.embedding_dim
        
        # Generate embedding
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def generate_embeddings_for_chunks(self, chunks: List[Dict], 
                                       batch_size: int = 32) -> List[Dict]:
        """
        Generate embeddings for all chunks in a list
        
        Args:
            chunks: List of chunk dictionaries
            batch_size: Batch size for embedding generation
            
        Returns:
            List of chunks with added 'embedding' field
        """
        print(f"Generating embeddings for {len(chunks)} chunks...")
        
        # Prepare texts for embedding
        texts_to_embed = []
        chunk_indices = []
        
        for idx, chunk in enumerate(chunks):
            chunk_type = chunk.get("type", "")
            text_to_embed = None
            
            if chunk_type == "text":
                # Use text content directly
                text_to_embed = chunk.get("content", "")
            
            elif chunk_type == "table":
                # Generate table summary
                text_to_embed = self.generate_table_summary(chunk)
            
            elif chunk_type == "image":
                # Use image caption
                text_to_embed = chunk.get("caption", "")
            
            if text_to_embed:
                texts_to_embed.append(text_to_embed)
                chunk_indices.append(idx)
            else:
                # Empty text - will use zero vector
                texts_to_embed.append("")
                chunk_indices.append(idx)
        
        # Generate embeddings in batches
        print(f"Encoding {len(texts_to_embed)} texts in batches of {batch_size}...")
        embeddings = self.model.encode(
            texts_to_embed,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # Add embeddings to chunks
        for i, idx in enumerate(chunk_indices):
            chunks[idx]["embedding"] = embeddings[i].tolist()
            chunks[idx]["embedding_model"] = self.model_name
            chunks[idx]["embedding_dim"] = self.embedding_dim
        
        print(f"Generated embeddings for {len(chunks)} chunks")
        return chunks
    
    def process_json_file(self, input_file: str, output_file: Optional[str] = None,
                         batch_size: int = 32) -> str:
        """
        Process a JSON file with chunks and add embeddings
        
        Args:
            input_file: Path to input JSON file
            output_file: Path to output JSON file (if None, overwrites input)
            batch_size: Batch size for embedding generation
            
        Returns:
            Path to output file
        """
        # Load JSON file
        print(f"Loading chunks from: {input_file}")
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        chunks = data.get("chunks", [])
        
        if not chunks:
            print("No chunks found in file")
            return input_file
        
        # Generate embeddings
        chunks_with_embeddings = self.generate_embeddings_for_chunks(
            chunks, batch_size=batch_size
        )
        
        # Update data
        data["chunks"] = chunks_with_embeddings
        
        # Add embedding info to document_info
        if "document_info" not in data:
            data["document_info"] = {}
        
        data["document_info"]["embedding_model"] = self.model_name
        data["document_info"]["embedding_dim"] = self.embedding_dim
        
        # Save to output file
        if output_file is None:
            output_file = input_file
        
        print(f"Saving chunks with embeddings to: {output_file}")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(chunks_with_embeddings)} chunks with embeddings")
        return output_file


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate embeddings for PDF chunks"
    )
    parser.add_argument(
        "input_file",
        help="Path to input JSON file with chunks"
    )
    parser.add_argument(
        "-o", "--output",
        help="Path to output JSON file (default: overwrites input)"
    )
    parser.add_argument(
        "-m", "--model",
        default="all-MiniLM-L6-v2",
        help="Sentence transformer model name (default: all-MiniLM-L6-v2)"
    )
    parser.add_argument(
        "-b", "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation (default: 32)"
    )
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input_file):
        print(f"Error: Input file not found: {args.input_file}")
        return
    
    # Initialize generator
    generator = EmbeddingGenerator(model_name=args.model)
    
    # Process file
    output_file = generator.process_json_file(
        args.input_file,
        args.output,
        batch_size=args.batch_size
    )
    
    print(f"\n✓ Embeddings generated successfully!")
    print(f"  Output file: {output_file}")
    print(f"  Model: {args.model}")
    print(f"  Embedding dimension: {generator.embedding_dim}")


if __name__ == "__main__":
    main()


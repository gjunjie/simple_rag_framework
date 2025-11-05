"""
Convenience script to generate embeddings for all JSON chunk files in the output directory
"""

import os
import glob
from embedding_generator import EmbeddingGenerator


def main():
    """Generate embeddings for all JSON files in the output directory"""
    output_dir = "output"
    
    # Find all JSON files in output directory
    json_files = glob.glob(os.path.join(output_dir, "*_chunks.json"))
    
    if not json_files:
        print(f"No JSON chunk files found in {output_dir}/")
        print("Please run pdf_chunker.py first to generate chunk files.")
        return
    
    print(f"Found {len(json_files)} JSON chunk file(s)")
    print(f"Files: {[os.path.basename(f) for f in json_files]}\n")
    
    # Initialize embedding generator
    try:
        generator = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    except ImportError as e:
        print(f"Error: {e}")
        print("\nPlease install sentence-transformers:")
        print("  pip install sentence-transformers")
        return
    
    # Process each file
    for json_file in json_files:
        print(f"\n{'='*60}")
        print(f"Processing: {os.path.basename(json_file)}")
        print(f"{'='*60}")
        
        try:
            generator.process_json_file(json_file, batch_size=32)
            print(f"✓ Successfully processed {os.path.basename(json_file)}")
        except Exception as e:
            print(f"✗ Error processing {os.path.basename(json_file)}: {e}")
            continue
    
    print(f"\n{'='*60}")
    print("Embedding generation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()


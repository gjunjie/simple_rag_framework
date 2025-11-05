"""
PDF Chunking System with Table and Image Processing
Removes headers/footers, extracts tables as JSON, processes images with BLIP captions
"""

import fitz  # PyMuPDF
import json
import os
import re
from collections import Counter
from typing import List, Dict, Tuple, Optional
from PIL import Image
import io

# Try to import torch and transformers (may not be available on all Python versions)
try:
    import torch
    from transformers import BlipProcessor, BlipForConditionalGeneration
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: torch/transformers not available. Image captioning will be disabled.")


class PDFChunker:
    def __init__(self, pdf_path: str, output_dir: str = "output"):
        """
        Initialize PDF Chunker
        
        Args:
            pdf_path: Path to PDF file
            output_dir: Directory for output files (JSON and extracted images)
        """
        self.pdf_path = pdf_path
        self.output_dir = output_dir
        self.doc = None
        self.chunks = []
        self.header_footer_patterns = set()
        
        # Initialize BLIP model for image captioning
        self.blip_processor = None
        self.blip_model = None
        self._init_blip_model()
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "extracted_images"), exist_ok=True)
    
    def _init_blip_model(self):
        """Initialize BLIP model for image captioning"""
        if not TORCH_AVAILABLE:
            print("Warning: torch/transformers not available. Image captioning will be disabled.")
            self.blip_processor = None
            self.blip_model = None
            return
        
        try:
            print("Loading BLIP model...")
            self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
            if torch.cuda.is_available():
                self.blip_model = self.blip_model.to("cuda")
            print("BLIP model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load BLIP model: {e}")
            print("Image captioning will be skipped")
            self.blip_processor = None
            self.blip_model = None
    
    def load_pdf(self):
        """Load PDF document"""
        self.doc = fitz.open(self.pdf_path)
        print(f"Loaded PDF: {len(self.doc)} pages")
    
    def detect_header_footer(self) -> Tuple[set, set]:
        """
        Detect header and footer patterns by analyzing text position and repetition
        
        Returns:
            Tuple of (header_patterns, footer_patterns) sets
        """
        header_blocks = []
        footer_blocks = []
        all_text_blocks = []
        
        # Collect all text blocks with their positions
        for page_num in range(len(self.doc)):
            page = self.doc[page_num]
            blocks = page.get_text("dict")
            
            page_height = page.rect.height
            header_threshold = page_height * 0.15  # Top 15%
            footer_threshold = page_height * 0.85  # Bottom 15%
            
            for block in blocks["blocks"]:
                if "lines" not in block:
                    continue
                
                # Get block bounding box
                bbox = block["bbox"]
                block_y = bbox[1]  # Top Y coordinate
                block_bottom = bbox[3]  # Bottom Y coordinate
                
                # Extract text from block
                block_text = ""
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        block_text += span.get("text", "") + " "
                
                block_text = block_text.strip()
                
                if not block_text:
                    continue
                
                # Check if in header region
                if block_y < header_threshold:
                    header_blocks.append(block_text)
                # Check if in footer region
                elif block_bottom > footer_threshold:
                    footer_blocks.append(block_text)
                
                all_text_blocks.append((block_text, page_num))
        
        # Find frequently repeated patterns (likely headers/footers)
        header_counter = Counter(header_blocks)
        footer_counter = Counter(footer_blocks)
        
        # Get patterns that appear on multiple pages
        header_patterns = {text for text, count in header_counter.items() 
                          if count >= max(2, len(self.doc) * 0.3)}
        footer_patterns = {text for text, count in footer_counter.items() 
                          if count >= max(2, len(self.doc) * 0.3)}
        
        # Detect page numbers (numeric patterns)
        page_number_patterns = set()
        for text, page_num in all_text_blocks:
            # Match standalone numbers that might be page numbers
            numbers = re.findall(r'\b\d+\b', text)
            if len(numbers) == 1 and int(numbers[0]) == page_num + 1:
                page_number_patterns.add(text.strip())
        
        # Combine patterns
        all_header_footer_patterns = header_patterns | footer_patterns | page_number_patterns
        
        self.header_footer_patterns = all_header_footer_patterns
        print(f"Detected {len(all_header_footer_patterns)} header/footer patterns")
        
        return header_patterns, footer_patterns
    
    def is_header_footer(self, text: str) -> bool:
        """Check if text is a header/footer pattern"""
        text_clean = text.strip()
        
        # Check exact match
        if text_clean in self.header_footer_patterns:
            return True
        
        # Check if contains page number pattern
        if re.match(r'^\d+$', text_clean):
            # Check if it's a valid page number
            try:
                page_num = int(text_clean)
                if 1 <= page_num <= len(self.doc):
                    return True
            except ValueError:
                pass
        
        # Check substring match for common header/footer patterns
        for pattern in self.header_footer_patterns:
            if pattern in text_clean or text_clean in pattern:
                return True
        
        return False
    
    def extract_tables(self, page_num: int) -> List[Dict]:
        """
        Extract tables from a page
        
        Args:
            page_num: Page number (0-indexed)
            
        Returns:
            List of table dictionaries
        """
        page = self.doc[page_num]
        tables = []
        
        # Try to find tables using PyMuPDF's table detection
        try:
            # Get text blocks organized by structure
            blocks = page.get_text("dict")
            
            # Look for table-like structures (aligned text blocks)
            # This is a simplified approach - for better results, consider using camelot or tabula-py
            text_blocks = []
            for block in blocks["blocks"]:
                if "lines" not in block:
                    continue
                
                bbox = block["bbox"]
                block_text = ""
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        block_text += span.get("text", "") + " "
                
                if block_text.strip():
                    text_blocks.append({
                        "text": block_text.strip(),
                        "bbox": bbox,
                        "x": bbox[0],
                        "y": bbox[1]
                    })
            
            # Group blocks by vertical alignment (potential table rows)
            # This is a basic implementation - may need refinement
            if len(text_blocks) >= 3:  # Minimum table size
                # Sort by Y coordinate
                text_blocks.sort(key=lambda b: b["y"])
                
                # Check for regular spacing (potential table)
                y_coords = [b["y"] for b in text_blocks]
                avg_spacing = sum(y_coords[i+1] - y_coords[i] 
                                for i in range(len(y_coords)-1)) / (len(y_coords)-1)
                
                # If spacing is relatively regular, might be a table
                if avg_spacing > 0 and len(text_blocks) >= 3:
                    # Try to detect columns by X coordinates
                    x_coords = sorted(set([b["x"] for b in text_blocks]))
                    
                    if len(x_coords) >= 2:  # At least 2 columns
                        # Create table structure
                        rows = []
                        current_row = []
                        current_y = None
                        
                        for block in text_blocks:
                            if current_y is None or abs(block["y"] - current_y) > avg_spacing * 0.5:
                                if current_row:
                                    rows.append(current_row)
                                current_row = [block["text"]]
                                current_y = block["y"]
                            else:
                                current_row.append(block["text"])
                        
                        if current_row:
                            rows.append(current_row)
                        
                        if len(rows) >= 2:  # At least header + 1 row
                            # First row as headers
                            headers = rows[0] if len(rows[0]) > 1 else ["Column 1"]
                            table_rows = rows[1:] if len(rows) > 1 else []
                            
                            tables.append({
                                "type": "table",
                                "page": page_num + 1,
                                "headers": headers,
                                "rows": table_rows,
                                "metadata": {
                                    "num_rows": len(table_rows),
                                    "num_cols": len(headers)
                                }
                            })
        except Exception as e:
            print(f"Error extracting tables from page {page_num + 1}: {e}")
        
        return tables
    
    def extract_images(self, page_num: int) -> List[Dict]:
        """
        Extract images from a page and generate captions
        
        Args:
            page_num: Page number (0-indexed)
            
        Returns:
            List of image dictionaries with captions
        """
        page = self.doc[page_num]
        images = []
        
        try:
            image_list = page.get_images()
            
            for img_idx, img in enumerate(image_list):
                try:
                    # Get image data
                    xref = img[0]
                    base_image = self.doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    # Save image
                    image_filename = f"img_page_{page_num + 1}_idx_{img_idx}.{image_ext}"
                    image_path = os.path.join(self.output_dir, "extracted_images", image_filename)
                    
                    with open(image_path, "wb") as f:
                        f.write(image_bytes)
                    
                    # Generate caption using BLIP
                    caption = self.generate_image_caption(image_bytes)
                    
                    images.append({
                        "type": "image",
                        "page": page_num + 1,
                        "caption": caption,
                        "image_path": image_path,
                        "metadata": {
                            "image_index": img_idx,
                            "format": image_ext
                        }
                    })
                    
                except Exception as e:
                    print(f"Error processing image {img_idx} on page {page_num + 1}: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error extracting images from page {page_num + 1}: {e}")
        
        return images
    
    def generate_image_caption(self, image_bytes: bytes) -> str:
        """
        Generate caption for image using BLIP model
        
        Args:
            image_bytes: Image bytes
            
        Returns:
            Generated caption string
        """
        if not TORCH_AVAILABLE or self.blip_processor is None or self.blip_model is None:
            return "Image (captioning not available - torch/transformers not installed)"
        
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
            # Process image
            inputs = self.blip_processor(image, return_tensors="pt")
            
            # Move to device if CUDA available
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            # Generate caption
            with torch.no_grad():
                out = self.blip_model.generate(**inputs, max_length=50, num_beams=3)
            
            caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
            return caption.strip()
            
        except Exception as e:
            print(f"Error generating caption: {e}")
            return "Image (caption generation failed)"
    
    def extract_text_chunks(self, page_num: int, chunk_size: int = 1024, 
                           chunk_overlap: int = 100) -> List[Dict]:
        """
        Extract and chunk text from a page (excluding headers/footers)
        
        Args:
            page_num: Page number (0-indexed)
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks in characters
            
        Returns:
            List of text chunk dictionaries
        """
        page = self.doc[page_num]
        blocks = page.get_text("dict")
        
        # Collect text blocks (excluding headers/footers)
        text_blocks = []
        page_height = page.rect.height
        header_threshold = page_height * 0.15
        footer_threshold = page_height * 0.85
        
        for block in blocks["blocks"]:
            if "lines" not in block:
                continue
            
            bbox = block["bbox"]
            block_y = bbox[1]
            block_bottom = bbox[3]
            
            # Skip header/footer regions
            if block_y < header_threshold or block_bottom > footer_threshold:
                continue
            
            # Extract text
            block_text = ""
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    block_text += span.get("text", "") + " "
            
            block_text = block_text.strip()
            
            # Skip if empty or is header/footer pattern
            if not block_text or self.is_header_footer(block_text):
                continue
            
            text_blocks.append(block_text)
        
        # Combine text blocks
        full_text = "\n\n".join(text_blocks)
        
        # Chunk text
        chunks = []
        if full_text:
            start = 0
            chunk_id = 0
            
            while start < len(full_text):
                end = start + chunk_size
                chunk_text = full_text[start:end]
                
                # Try to break at sentence or paragraph boundary
                if end < len(full_text):
                    # Look for paragraph break
                    para_break = chunk_text.rfind("\n\n")
                    if para_break > chunk_size * 0.5:  # If break is not too early
                        chunk_text = chunk_text[:para_break]
                        end = start + para_break
                    else:
                        # Look for sentence break
                        sent_break = max(
                            chunk_text.rfind(". "),
                            chunk_text.rfind(".\n"),
                            chunk_text.rfind("! "),
                            chunk_text.rfind("? ")
                        )
                        if sent_break > chunk_size * 0.5:
                            chunk_text = chunk_text[:sent_break + 2]
                            end = start + sent_break + 2
                
                if chunk_text.strip():
                    chunks.append({
                        "type": "text",
                        "page": page_num + 1,
                        "content": chunk_text.strip(),
                        "metadata": {
                            "chunk_size": len(chunk_text),
                            "start_char": start,
                            "end_char": end
                        }
                    })
                
                # Move start position with overlap
                start = end - chunk_overlap
                if start < 0:
                    start = 0
                
                chunk_id += 1
        
        return chunks
    
    def process_pdf(self, chunk_size: int = 1024, chunk_overlap: int = 100):
        """
        Process entire PDF: extract text, tables, and images
        
        Args:
            chunk_size: Text chunk size in characters
            chunk_overlap: Overlap between chunks
        """
        if self.doc is None:
            self.load_pdf()
        
        print("Detecting headers and footers...")
        self.detect_header_footer()
        
        print("Processing pages...")
        all_chunks = []
        
        for page_num in range(len(self.doc)):
            print(f"Processing page {page_num + 1}/{len(self.doc)}...")
            
            # Extract tables
            tables = self.extract_tables(page_num)
            for table in tables:
                all_chunks.append(table)
            
            # Extract images
            images = self.extract_images(page_num)
            for image in images:
                all_chunks.append(image)
            
            # Extract and chunk text
            text_chunks = self.extract_text_chunks(page_num, chunk_size, chunk_overlap)
            all_chunks.extend(text_chunks)
        
        # Sort chunks by page number
        all_chunks.sort(key=lambda x: (x["page"], x.get("metadata", {}).get("chunk_index", 0)))
        
        # Add chunk IDs
        for idx, chunk in enumerate(all_chunks):
            if "chunk_id" not in chunk:
                chunk["chunk_id"] = idx
        
        self.chunks = all_chunks
        print(f"Processed {len(all_chunks)} chunks")
    
    def save_to_json(self, output_file: str = "output_chunks.json"):
        """
        Save chunks to JSON file
        
        Args:
            output_file: Output JSON filename
        """
        output_path = os.path.join(self.output_dir, output_file)
        
        # Get document info
        doc_info = {
            "source_file": self.pdf_path,
            "total_pages": len(self.doc) if self.doc else 0,
            "total_chunks": len(self.chunks),
            "chunk_types": {
                "text": sum(1 for c in self.chunks if c["type"] == "text"),
                "table": sum(1 for c in self.chunks if c["type"] == "table"),
                "image": sum(1 for c in self.chunks if c["type"] == "image")
            }
        }
        
        output_data = {
            "document_info": doc_info,
            "chunks": self.chunks
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved chunks to {output_path}")
        return output_path
    
    def close(self):
        """Close PDF document"""
        if self.doc:
            self.doc.close()


def main():
    """Main function for testing"""
    import sys
    
    # Test with test_document files
    test_files = [
        "test_document/image_extraction_example.pdf",
        "test_document/table_extraction_example.pdf"
    ]
    
    for pdf_file in test_files:
        if not os.path.exists(pdf_file):
            print(f"File not found: {pdf_file}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing: {pdf_file}")
        print(f"{'='*60}\n")
        
        chunker = PDFChunker(pdf_file, output_dir="output")
        
        try:
            chunker.process_pdf(chunk_size=1024, chunk_overlap=100)
            
            # Generate output filename
            base_name = os.path.splitext(os.path.basename(pdf_file))[0]
            output_file = f"{base_name}_chunks.json"
            
            chunker.save_to_json(output_file)
            
        finally:
            chunker.close()


if __name__ == "__main__":
    main()


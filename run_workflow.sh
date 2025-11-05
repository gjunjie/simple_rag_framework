#!/bin/bash
# Complete RAG System Workflow Script

echo "=========================================="
echo "RAG System - Complete Workflow"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "⚠️  Virtual environment not found. Setting up..."
    python3 setup_env.py
    echo ""
    echo "Please run this script again after setup completes."
    exit 1
fi

# Set Python interpreter path
PYTHON=".venv/bin/python"
if [ ! -f "$PYTHON" ]; then
    echo "❌ Error: Python interpreter not found in virtual environment"
    echo "Please run: python3 setup_env.py"
    exit 1
fi

# Verify dependencies are installed
echo "Checking dependencies..."
if ! "$PYTHON" -c "import fitz" 2>/dev/null; then
    echo "⚠️  Dependencies not installed. Installing now..."
    "$PYTHON" -m pip install --upgrade pip
    "$PYTHON" -m pip install -r requirements.txt
fi

echo "Step 1: Processing PDFs..."
echo "----------------------------------------"
"$PYTHON" pdf_chunker.py
if [ $? -ne 0 ]; then
    echo "❌ Error in Step 1. Please check the error messages above."
    exit 1
fi
echo ""

echo "Step 2: Generating embeddings..."
echo "----------------------------------------"
"$PYTHON" generate_embeddings.py
if [ $? -ne 0 ]; then
    echo "❌ Error in Step 2. Please check the error messages above."
    exit 1
fi
echo ""

echo "Step 3: Indexing to Elasticsearch..."
echo "----------------------------------------"
echo "⚠️  Make sure Elasticsearch is running!"
echo ""

# Find JSON files with embeddings
JSON_FILES=$(find output -name "*_chunks_with_embeddings.json" 2>/dev/null | head -1)

if [ -z "$JSON_FILES" ]; then
    # Fallback to chunks without embeddings
    JSON_FILES=$(find output -name "*_chunks.json" 2>/dev/null | head -1)
fi

if [ -z "$JSON_FILES" ]; then
    echo "❌ No JSON files found in output/ directory"
    echo "Please check if Step 1 and 2 completed successfully."
    exit 1
fi

echo "Found JSON file: $JSON_FILES"
echo "Indexing to Elasticsearch..."
"$PYTHON" elasticsearch_indexer.py "$JSON_FILES" -i rag_chunks --delete-existing
echo ""

echo "=========================================="
echo "✅ Workflow complete!"
echo "=========================================="
echo ""
echo "You can now query the index using:"
echo "  python retriever.py \"your query\" -i rag_chunks -k 10"
echo ""


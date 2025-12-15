#!/bin/bash

echo "Starting RAG Data Pipeline..."

# 1. Run the Crawler
echo "--------------------------------"
echo "Step 1: Crawling website..."
python3 scrape_arham.py

# 2. Run the Cleaner
echo "--------------------------------"
echo "Step 2: Cleaning data..."
python3 clean_data.py

echo "--------------------------------"
echo "Step 3: Chunking data for RAG..."
python3 chunk_data.py

echo "--------------------------------"
echo "Pipeline Complete."
echo "Final RAG data available in: arham_rag_ready_chunks.json"

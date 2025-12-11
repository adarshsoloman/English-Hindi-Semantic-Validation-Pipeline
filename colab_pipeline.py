# =============================================================================
# 🚀 ENGLISH-HINDI SEMANTIC VALIDATION PIPELINE (Google Colab Version)
# =============================================================================
# 
# SETUP INSTRUCTIONS:
# 1. Create folders in Google Drive:
#    - MyDrive/semantic_validation/input/   (put your chunk files here)
#    - MyDrive/semantic_validation/output/  (results will be saved here)
#
# 2. Upload your chunk files to the input folder
#
# 3. Run this cell!
# =============================================================================

# ============== CONFIGURATION (MODIFY THESE) ==============
INPUT_FOLDER = "/content/drive/MyDrive/semantic_validation/input"   # Where your chunks are
OUTPUT_FOLDER = "/content/drive/MyDrive/semantic_validation/output" # Where results go
SIMILARITY_THRESHOLD = 0.75
BATCH_SIZE = 100
# ==========================================================

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install dependencies
!pip install -q sentence-transformers googletrans==4.0.0-rc1 tqdm

import json
import os
import time
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import numpy as np
from scipy.spatial.distance import cosine
from googletrans import Translator
from sentence_transformers import SentenceTransformer

# Create output folder
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load embedding model
print("📥 Loading embedding model...")
embedding_model = SentenceTransformer("l3cube-pune/hindi-sentence-similarity-sbert")
print("✅ Model loaded!")

# Initialize translator
translator = Translator()

def translate_to_hindi(text):
    """Translate English to Hindi."""
    try:
        result = translator.translate(text, src='en', dest='hi')
        return result.text
    except Exception as e:
        print(f"⚠️ Translation error: {e}")
        return ""

def get_embedding(text):
    """Get embedding for text."""
    if not text:
        return None
    return embedding_model.encode(text)

def compute_similarity(emb1, emb2):
    """Compute cosine similarity."""
    if emb1 is None or emb2 is None:
        return 0.0
    return float(1 - cosine(emb1, emb2))

def process_chunk(input_path, output_folder, threshold=0.75, batch_size=100):
    """Process a single chunk file."""
    chunk_name = Path(input_path).stem
    accepted_path = os.path.join(output_folder, f"{chunk_name}_accepted.jsonl")
    rejected_path = os.path.join(output_folder, f"{chunk_name}_rejected.jsonl")
    
    # Load pairs
    pairs = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                en = data.get('english') or data.get('en', '')
                hi = data.get('hindi') or data.get('hi', '')
                if en and hi:
                    pairs.append({'en': en, 'hi': hi})
            except:
                pass
    
    print(f"📂 Loaded {len(pairs)} pairs from {chunk_name}")
    
    accepted = 0
    rejected = 0
    
    with open(accepted_path, 'w', encoding='utf-8') as f_acc, \
         open(rejected_path, 'w', encoding='utf-8') as f_rej:
        
        for i in tqdm(range(0, len(pairs), batch_size), desc=f"Processing {chunk_name}"):
            batch = pairs[i:i+batch_size]
            
            for pair in batch:
                # Translate
                hi_translated = translate_to_hindi(pair['en'])
                time.sleep(0.1)  # Rate limit protection
                
                # Get embeddings
                emb_original = get_embedding(pair['hi'])
                emb_translated = get_embedding(hi_translated)
                
                # Compute similarity
                sim = compute_similarity(emb_original, emb_translated)
                
                result = {
                    'en': pair['en'],
                    'hi_original': pair['hi'],
                    'hi_translated': hi_translated,
                    'similarity': round(sim, 4)
                }
                
                if sim >= threshold:
                    f_acc.write(json.dumps(result, ensure_ascii=False) + '\n')
                    accepted += 1
                else:
                    f_rej.write(json.dumps(result, ensure_ascii=False) + '\n')
                    rejected += 1
    
    return {'chunk': chunk_name, 'total': len(pairs), 'accepted': accepted, 'rejected': rejected}

# ============== MAIN PROCESSING ==============
print("\n" + "="*60)
print("🚀 SEMANTIC VALIDATION PIPELINE - COLAB VERSION")
print("="*60)
print(f"📁 Input folder: {INPUT_FOLDER}")
print(f"📁 Output folder: {OUTPUT_FOLDER}")
print(f"⚙️ Threshold: {SIMILARITY_THRESHOLD}")

# Find all chunk files
chunk_files = sorted(Path(INPUT_FOLDER).glob("*.jsonl"))
print(f"📂 Found {len(chunk_files)} chunk files\n")

if not chunk_files:
    print("❌ No .jsonl files found in input folder!")
else:
    results = []
    start_time = datetime.now()
    
    for i, chunk_path in enumerate(chunk_files, 1):
        print(f"\n[{i}/{len(chunk_files)}] {chunk_path.name}")
        result = process_chunk(str(chunk_path), OUTPUT_FOLDER, SIMILARITY_THRESHOLD, BATCH_SIZE)
        results.append(result)
        rate = result['accepted'] / max(result['total'], 1) * 100
        print(f"    ✅ {result['accepted']} accepted, ❌ {result['rejected']} rejected ({rate:.1f}%)")
    
    # Summary
    duration = (datetime.now() - start_time).total_seconds()
    total_pairs = sum(r['total'] for r in results)
    total_accepted = sum(r['accepted'] for r in results)
    
    print("\n" + "="*60)
    print("📋 COMPLETE!")
    print("="*60)
    print(f"  Total Pairs: {total_pairs:,}")
    print(f"  Accepted: {total_accepted:,} ({total_accepted/max(total_pairs,1)*100:.1f}%)")
    print(f"  Duration: {duration:.1f}s")
    print(f"\n📁 Results saved to: {OUTPUT_FOLDER}")

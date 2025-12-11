#!/usr/bin/env python3
"""
Batch Processor for English-Hindi Semantic Validation Pipeline

Processes all chunk files from the chunks/ directory.
"""

import json
import pickle
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
from scipy.spatial.distance import cosine
from tqdm import tqdm
from googletrans import Translator

# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).parent
CHUNKS_DIR = PROJECT_ROOT / "chunks"
OUTPUT_DIR = PROJECT_ROOT / "output"
CACHE_DIR = PROJECT_ROOT / "cache"
LOGS_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRANSLATIONS_CACHE = CACHE_DIR / "translations.pkl"
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings.pkl"
PROCESSING_LOG = LOGS_DIR / "batch_processing_log.txt"
THRESHOLDS_CONFIG = CONFIG_DIR / "thresholds.json"

# Embedding model
EMBEDDING_MODEL = "l3cube-pune/hindi-sentence-similarity-sbert"

# Global embedding model
_embedding_model = None


# =============================================================================
# LOGGING
# =============================================================================

class Logger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        
    def log(self, message: str, level: str = "INFO"):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(log_entry + "\n")
        if level in ("ERROR", "WARNING"):
            print(log_entry)


# =============================================================================
# CACHE
# =============================================================================

class Cache:
    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = self._load()
    
    def _load(self) -> Dict:
        if self.cache_path.exists():
            try:
                with open(self.cache_path, 'rb') as f:
                    return pickle.load(f)
            except:
                return {}
        return {}
    
    def save(self):
        with open(self.cache_path, 'wb') as f:
            pickle.dump(self._cache, f)
    
    def get(self, key: str):
        return self._cache.get(key)
    
    def set(self, key: str, value):
        self._cache[key] = value
    
    def __contains__(self, key: str) -> bool:
        return key in self._cache
    
    def __len__(self) -> int:
        return len(self._cache)


# =============================================================================
# TRANSLATION (Google Translate)
# =============================================================================

def translate_batch(texts: List[str], cache: Cache, logger: Logger) -> List[str]:
    """Translate English texts to Hindi using Google Translate."""
    results = [""] * len(texts)
    to_translate = []
    
    for i, text in enumerate(texts):
        if text in cache:
            results[i] = cache.get(text)
        else:
            to_translate.append((i, text))
    
    if not to_translate:
        return results
    
    translator = Translator()
    
    for idx, text in tqdm(to_translate, desc="  Translating", leave=False):
        try:
            result = translator.translate(text, src='en', dest='hi')
            translation = result.text
            cache.set(text, translation)
            results[idx] = translation
        except Exception as e:
            logger.log(f"Translation error: {e}", "ERROR")
            results[idx] = ""
        
        # Small delay to avoid rate limiting
        time.sleep(0.1)
    
    return results


# =============================================================================
# EMBEDDINGS
# =============================================================================

def load_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        print("  📥 Loading embedding model...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def generate_embeddings(texts: List[str], cache: Cache, batch_size: int = 32) -> List[np.ndarray]:
    """Generate embeddings with caching."""
    model = load_embedding_model()
    results = [None] * len(texts)
    to_embed = []
    
    for i, text in enumerate(texts):
        if text and text in cache:
            results[i] = cache.get(text)
        elif text:
            to_embed.append((i, text))
    
    if not to_embed:
        return results
    
    indices = [x[0] for x in to_embed]
    texts_to_embed = [x[1] for x in to_embed]
    
    for batch_start in tqdm(range(0, len(texts_to_embed), batch_size), desc="  Embedding", leave=False):
        batch_end = min(batch_start + batch_size, len(texts_to_embed))
        batch_texts = texts_to_embed[batch_start:batch_end]
        batch_indices = indices[batch_start:batch_end]
        
        embeddings = model.encode(batch_texts, show_progress_bar=False)
        
        for idx, text, emb in zip(batch_indices, batch_texts, embeddings):
            results[idx] = emb
            cache.set(text, emb)
    
    return results


# =============================================================================
# SIMILARITY
# =============================================================================

def compute_similarity(emb1, emb2) -> float:
    if emb1 is None or emb2 is None:
        return 0.0
    return float(1 - cosine(emb1, emb2))


# =============================================================================
# PROCESS SINGLE CHUNK
# =============================================================================

def process_chunk(
    chunk_path: Path,
    output_dir: Path,
    trans_cache: Cache,
    embed_cache: Cache,
    logger: Logger,
    threshold: float = 0.75,
    batch_size: int = 100
) -> Dict:
    """Process a single chunk file."""
    
    chunk_name = chunk_path.stem
    accepted_path = output_dir / f"{chunk_name}_accepted.jsonl"
    rejected_path = output_dir / f"{chunk_name}_rejected.jsonl"
    
    # Load pairs
    pairs = []
    with open(chunk_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                # Handle both "english"/"hindi" and "en"/"hi" formats
                en = data.get('english') or data.get('en', '')
                hi = data.get('hindi') or data.get('hi', '')
                if en and hi:
                    pairs.append({'en': en, 'hi': hi, 'line_num': line_num})
            except:
                pass
    
    total = len(pairs)
    accepted = 0
    rejected = 0
    
    # Process in batches
    with open(accepted_path, 'w', encoding='utf-8') as f_acc, \
         open(rejected_path, 'w', encoding='utf-8') as f_rej:
        
        for batch_start in tqdm(range(0, total, batch_size), desc=f"  {chunk_name}", leave=False):
            batch_end = min(batch_start + batch_size, total)
            batch = pairs[batch_start:batch_end]
            
            # Get English texts and original Hindi
            en_texts = [p['en'] for p in batch]
            hi_original = [p['hi'] for p in batch]
            
            # Translate
            hi_translated = translate_batch(en_texts, trans_cache, logger)
            
            # Embed all Hindi texts
            all_hindi = hi_original + hi_translated
            all_embeddings = generate_embeddings(all_hindi, embed_cache)
            
            hi1_emb = all_embeddings[:len(batch)]
            hi2_emb = all_embeddings[len(batch):]
            
            # Compute similarities and classify
            for i, pair in enumerate(batch):
                sim = compute_similarity(hi1_emb[i], hi2_emb[i])
                
                result = {
                    'en': pair['en'],
                    'hi_original': pair['hi'],
                    'hi_translated': hi_translated[i],
                    'similarity': round(sim, 4)
                }
                
                if sim >= threshold:
                    f_acc.write(json.dumps(result, ensure_ascii=False) + '\n')
                    accepted += 1
                else:
                    f_rej.write(json.dumps(result, ensure_ascii=False) + '\n')
                    rejected += 1
            
            # Save caches periodically
            if batch_start % (batch_size * 10) == 0:
                trans_cache.save()
                embed_cache.save()
    
    # Final save
    trans_cache.save()
    embed_cache.save()
    
    return {
        'chunk': chunk_name,
        'total': total,
        'accepted': accepted,
        'rejected': rejected,
        'accepted_rate': round(accepted / max(total, 1) * 100, 2)
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "="*60)
    print("🚀 BATCH PROCESSOR - English-Hindi Semantic Validation")
    print("="*60)
    
    # Setup
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = Logger(PROCESSING_LOG)
    
    # Load config
    threshold = 0.75
    if THRESHOLDS_CONFIG.exists():
        with open(THRESHOLDS_CONFIG) as f:
            threshold = json.load(f).get('similarity_threshold', 0.75)
    
    print(f"\n⚙️ Threshold: {threshold}")
    
    # Initialize caches
    trans_cache = Cache(TRANSLATIONS_CACHE)
    embed_cache = Cache(EMBEDDINGS_CACHE)
    print(f"📦 Cache: {len(trans_cache)} translations, {len(embed_cache)} embeddings")
    
    # Find chunk files
    chunk_files = sorted(CHUNKS_DIR.glob("*.jsonl"))
    
    # Check for single chunk argument
    if len(sys.argv) > 1:
        chunk_num = sys.argv[1]
        # Filter to specific chunk
        chunk_files = [f for f in chunk_files if chunk_num in f.name]
        if not chunk_files:
            print(f"❌ No chunk file matching '{chunk_num}' found")
            print(f"   Available: {[f.name for f in sorted(CHUNKS_DIR.glob('*.jsonl'))]}")
            return
    
    print(f"📁 Processing {len(chunk_files)} chunk file(s)\n")
    
    if not chunk_files:
        print("❌ No chunk files found in chunks/ directory")
        return
    
    # Process each chunk
    results = []
    start_time = datetime.now()
    
    for i, chunk_path in enumerate(chunk_files, 1):
        print(f"\n[{i}/{len(chunk_files)}] Processing {chunk_path.name}...")
        logger.log(f"Processing {chunk_path.name}")
        
        result = process_chunk(
            chunk_path, OUTPUT_DIR, trans_cache, embed_cache, logger, threshold
        )
        results.append(result)
        
        print(f"    ✅ {result['accepted']} accepted, ❌ {result['rejected']} rejected ({result['accepted_rate']}%)")
    
    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    total_processed = sum(r['total'] for r in results)
    total_accepted = sum(r['accepted'] for r in results)
    total_rejected = sum(r['rejected'] for r in results)
    
    summary = {
        'timestamp': end_time.isoformat(),
        'duration_seconds': round(duration, 2),
        'threshold': threshold,
        'chunks_processed': len(results),
        'total_pairs': total_processed,
        'total_accepted': total_accepted,
        'total_rejected': total_rejected,
        'overall_acceptance_rate': round(total_accepted / max(total_processed, 1) * 100, 2),
        'translation_cache_size': len(trans_cache),
        'embedding_cache_size': len(embed_cache),
        'chunk_results': results
    }
    
    # Save summary
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS_DIR / "batch_summary_report.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*60)
    print("📋 PROCESSING COMPLETE")
    print("="*60)
    print(f"  Chunks Processed:  {len(results)}")
    print(f"  Total Pairs:       {total_processed:,}")
    print(f"  Accepted:          {total_accepted:,} ({summary['overall_acceptance_rate']}%)")
    print(f"  Rejected:          {total_rejected:,}")
    print(f"  Duration:          {duration:.1f}s")
    print(f"\n📁 Output saved to: {OUTPUT_DIR}")
    print(f"📊 Summary report:  {summary_path}")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        sys.exit(1)

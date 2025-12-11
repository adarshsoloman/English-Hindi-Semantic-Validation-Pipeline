#!/usr/bin/env python3
"""
English–Hindi Semantic Validation Pipeline

Validates EN-HI sentence pairs by comparing original Hindi (HI1)
with back-translated Hindi (HI2) using semantic similarity.
"""

import json
import pickle
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
from scipy.spatial.distance import cosine
from tqdm import tqdm

# Lazy imports for heavy libraries
_translator = None
_tokenizer = None
_embedding_model = None


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
LOGS_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"
REPORTS_DIR = PROJECT_ROOT / "reports"

INPUT_FILE = DATA_DIR / "input_pairs.jsonl"
ACCEPTED_FILE = DATA_DIR / "accepted.jsonl"
REJECTED_FILE = DATA_DIR / "rejected.jsonl"
TRANSLATIONS_CACHE = CACHE_DIR / "translations.pkl"
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings.pkl"
PROCESSING_LOG = LOGS_DIR / "processing_log.txt"
THRESHOLDS_CONFIG = CONFIG_DIR / "thresholds.json"
SUMMARY_REPORT = REPORTS_DIR / "summary_report.json"

# Model configuration
TRANSLATION_MODEL = "ai4bharat/indictrans2-en-indic-1B"
EMBEDDING_MODEL = "l3cube-pune/hindi-sentence-similarity-sbert"


# =============================================================================
# LOGGING UTILITIES
# =============================================================================

class PipelineLogger:
    """Manages logging to file and console."""
    
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_header()
    
    def _write_header(self):
        """Write session header to log file."""
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Pipeline Session Started: {datetime.now().isoformat()}\n")
            f.write(f"{'='*60}\n\n")
    
    def log(self, message: str, level: str = "INFO"):
        """Log a message to file and optionally to console."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(log_entry + "\n")
        
        if level in ("ERROR", "WARNING"):
            print(log_entry)
    
    def log_stats(self, stats: Dict[str, Any]):
        """Log processing statistics."""
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(f"\n--- Statistics Update ---\n")
            for key, value in stats.items():
                f.write(f"  {key}: {value}\n")
            f.write(f"-------------------------\n\n")


# =============================================================================
# CACHE UTILITIES
# =============================================================================

class CacheManager:
    """Manages pickle-based caching for translations and embeddings."""
    
    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: Dict = self._load_cache()
    
    def _load_cache(self) -> Dict:
        """Load cache from disk."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception:
                return {}
        return {}
    
    def save(self):
        """Persist cache to disk."""
        with open(self.cache_path, 'wb') as f:
            pickle.dump(self._cache, f)
    
    def get(self, key: str) -> Optional[Any]:
        """Retrieve value from cache."""
        return self._cache.get(key)
    
    def set(self, key: str, value: Any):
        """Store value in cache."""
        self._cache[key] = value
    
    def __len__(self) -> int:
        return len(self._cache)
    
    def __contains__(self, key: str) -> bool:
        return key in self._cache


# =============================================================================
# TRANSLATION MODULE (Google Translate)
# =============================================================================

def translate_english_to_hindi(
    english_text: str, 
    cache: CacheManager,
    logger: PipelineLogger
) -> Optional[str]:
    """Translate English text to Hindi using Google Translate with caching."""
    
    # Check cache first
    if english_text in cache:
        return cache.get(english_text)
    
    try:
        from googletrans import Translator
        translator = Translator()
        
        result = translator.translate(english_text, src='en', dest='hi')
        hindi_text = result.text
        
        # Cache result
        cache.set(english_text, hindi_text)
        
        return hindi_text
    
    except Exception as e:
        logger.log(f"Translation error for '{english_text[:50]}...': {e}", "ERROR")
        return None


def batch_translate(
    english_texts: List[str],
    cache: CacheManager,
    logger: PipelineLogger
) -> List[Optional[str]]:
    """Translate a batch of English texts to Hindi using Google Translate."""
    
    results = []
    uncached_indices = []
    uncached_texts = []
    
    # Separate cached from uncached
    for i, text in enumerate(english_texts):
        if text in cache:
            results.append((i, cache.get(text)))
        else:
            uncached_indices.append(i)
            uncached_texts.append(text)
            results.append((i, None))
    
    if not uncached_texts:
        return [r[1] for r in sorted(results)]
    
    # Translate uncached texts using Google Translate
    print(f"\n🔄 Translating {len(uncached_texts)} sentences via Google Translate...")
    
    from googletrans import Translator
    translator = Translator()
    
    for idx, text in tqdm(zip(uncached_indices, uncached_texts), 
                          total=len(uncached_texts), 
                          desc="Translation"):
        try:
            result = translator.translate(text, src='en', dest='hi')
            translation = result.text
            cache.set(text, translation)
            results[idx] = (idx, translation)
        except Exception as e:
            logger.log(f"Translation error: {e}", "ERROR")
            results[idx] = (idx, "")
    
    cache.save()
    logger.log(f"Completed translation of {len(uncached_texts)} sentences. Cache size: {len(cache)}")
    
    return [r[1] for r in sorted(results)]


# =============================================================================
# EMBEDDING MODULE
# =============================================================================

def load_embedding_model():
    """Lazy load the embedding model."""
    global _embedding_model
    
    if _embedding_model is not None:
        return _embedding_model
    
    print("\n📥 Loading embedding model...")
    
    from sentence_transformers import SentenceTransformer
    
    _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"✅ Embedding model loaded: {EMBEDDING_MODEL}")
    
    return _embedding_model


def generate_embeddings(
    texts: List[str],
    cache: CacheManager,
    logger: PipelineLogger,
    batch_size: int = 32
) -> List[Optional[np.ndarray]]:
    """Generate embeddings for a list of texts with caching."""
    
    model = load_embedding_model()
    results = [None] * len(texts)
    uncached_indices = []
    uncached_texts = []
    
    # Separate cached from uncached
    for i, text in enumerate(texts):
        if text and text in cache:
            results[i] = cache.get(text)
        elif text:
            uncached_indices.append(i)
            uncached_texts.append(text)
    
    if not uncached_texts:
        return results
    
    # Generate embeddings in batches
    print(f"\n🔢 Generating embeddings for {len(uncached_texts)} sentences...")
    
    for batch_start in tqdm(range(0, len(uncached_texts), batch_size), desc="Embedding"):
        batch_end = min(batch_start + batch_size, len(uncached_texts))
        batch_texts = uncached_texts[batch_start:batch_end]
        batch_indices = uncached_indices[batch_start:batch_end]
        
        try:
            embeddings = model.encode(batch_texts, show_progress_bar=False)
            
            for idx, text, emb in zip(batch_indices, batch_texts, embeddings):
                results[idx] = emb
                cache.set(text, emb)
        
        except Exception as e:
            logger.log(f"Embedding error for batch {batch_start}-{batch_end}: {e}", "ERROR")
    
    cache.save()
    logger.log(f"Generated embeddings for {len(uncached_texts)} texts. Cache size: {len(cache)}")
    
    return results


# =============================================================================
# SIMILARITY COMPUTATION
# =============================================================================

def compute_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity between two embeddings."""
    if emb1 is None or emb2 is None:
        return 0.0
    
    # scipy.cosine returns distance, so we subtract from 1
    similarity = 1 - cosine(emb1, emb2)
    return float(similarity)


def compare_embeddings(
    hi1_embeddings: List[np.ndarray],
    hi2_embeddings: List[np.ndarray],
    logger: PipelineLogger
) -> List[float]:
    """Compare embeddings and return similarity scores."""
    
    print("\n📊 Computing similarities...")
    
    similarities = []
    for emb1, emb2 in tqdm(zip(hi1_embeddings, hi2_embeddings), 
                           total=len(hi1_embeddings), 
                           desc="Similarity"):
        sim = compute_cosine_similarity(emb1, emb2)
        similarities.append(sim)
    
    logger.log(f"Computed {len(similarities)} similarity scores")
    return similarities


# =============================================================================
# INPUT/OUTPUT HANDLING
# =============================================================================

def load_input_pairs(input_path: Path, logger: PipelineLogger) -> List[Dict]:
    """Load and validate input pairs from JSONL file."""
    
    if not input_path.exists():
        logger.log(f"Input file not found: {input_path}", "ERROR")
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    pairs = []
    malformed_count = 0
    
    print(f"\n📂 Loading input from {input_path}...")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                
                if 'en' not in data or 'hi' not in data:
                    logger.log(f"Line {line_num}: Missing 'en' or 'hi' field", "WARNING")
                    malformed_count += 1
                    continue
                
                pairs.append({
                    'en': data['en'],
                    'hi': data['hi'],
                    'line_num': line_num
                })
            
            except json.JSONDecodeError as e:
                logger.log(f"Line {line_num}: JSON parse error - {e}", "WARNING")
                malformed_count += 1
    
    logger.log(f"Loaded {len(pairs)} valid pairs. Skipped {malformed_count} malformed lines.")
    print(f"✅ Loaded {len(pairs)} pairs ({malformed_count} skipped)")
    
    return pairs


def write_results(
    pairs: List[Dict],
    similarities: List[float],
    threshold: float,
    logger: PipelineLogger
) -> Tuple[int, int]:
    """Write accepted and rejected pairs to separate files."""
    
    print(f"\n💾 Writing results (threshold: {threshold})...")
    
    accepted_count = 0
    rejected_count = 0
    
    # Clear existing output files
    ACCEPTED_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    with open(ACCEPTED_FILE, 'w', encoding='utf-8') as f_acc, \
         open(REJECTED_FILE, 'w', encoding='utf-8') as f_rej:
        
        for pair, similarity in tqdm(zip(pairs, similarities), 
                                      total=len(pairs), 
                                      desc="Writing"):
            result = {
                'en': pair['en'],
                'hi_original': pair['hi'],
                'hi_translated': pair.get('hi_translated', ''),
                'similarity': round(similarity, 4),
                'line_num': pair['line_num']
            }
            
            if similarity >= threshold:
                f_acc.write(json.dumps(result, ensure_ascii=False) + '\n')
                accepted_count += 1
            else:
                f_rej.write(json.dumps(result, ensure_ascii=False) + '\n')
                rejected_count += 1
    
    logger.log(f"Results written: {accepted_count} accepted, {rejected_count} rejected")
    print(f"✅ Accepted: {accepted_count} | Rejected: {rejected_count}")
    
    return accepted_count, rejected_count


# =============================================================================
# REPORTING
# =============================================================================

def generate_summary_report(
    total_pairs: int,
    accepted_count: int,
    rejected_count: int,
    malformed_count: int,
    translation_cache_size: int,
    embedding_cache_size: int,
    start_time: datetime,
    logger: PipelineLogger
) -> Dict:
    """Generate and save summary report."""
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    report = {
        'timestamp': end_time.isoformat(),
        'duration_seconds': round(duration, 2),
        'total_input_lines': total_pairs + malformed_count,
        'total_pairs_processed': total_pairs,
        'malformed_lines_skipped': malformed_count,
        'accepted_count': accepted_count,
        'rejected_count': rejected_count,
        'acceptance_rate': round(accepted_count / max(total_pairs, 1) * 100, 2),
        'rejection_rate': round(rejected_count / max(total_pairs, 1) * 100, 2),
        'translation_cache_size': translation_cache_size,
        'embedding_cache_size': embedding_cache_size,
        'output_files': {
            'accepted': str(ACCEPTED_FILE),
            'rejected': str(REJECTED_FILE)
        }
    }
    
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(SUMMARY_REPORT, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    logger.log(f"Summary report saved to {SUMMARY_REPORT}")
    
    return report


def print_summary(report: Dict):
    """Print formatted summary to console."""
    
    print("\n" + "="*60)
    print("📋 PIPELINE SUMMARY")
    print("="*60)
    print(f"  Total Processed:    {report['total_pairs_processed']}")
    print(f"  Accepted:           {report['accepted_count']} ({report['acceptance_rate']}%)")
    print(f"  Rejected:           {report['rejected_count']} ({report['rejection_rate']}%)")
    print(f"  Malformed Skipped:  {report['malformed_lines_skipped']}")
    print(f"  Duration:           {report['duration_seconds']}s")
    print(f"  Cache (Trans):      {report['translation_cache_size']} entries")
    print(f"  Cache (Embed):      {report['embedding_cache_size']} entries")
    print("="*60)
    print(f"\n📁 Results saved to:")
    print(f"   ✅ {ACCEPTED_FILE}")
    print(f"   ❌ {REJECTED_FILE}")
    print(f"   📊 {SUMMARY_REPORT}")
    print()


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def load_config() -> Dict:
    """Load configuration from thresholds.json."""
    
    if THRESHOLDS_CONFIG.exists():
        with open(THRESHOLDS_CONFIG, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    # Default configuration
    return {
        'similarity_threshold': 0.75,
        'batch_size': 32
    }


def run_pipeline():
    """Main pipeline orchestrator."""
    
    start_time = datetime.now()
    
    print("\n" + "="*60)
    print("🚀 English–Hindi Semantic Validation Pipeline")
    print("="*60)
    
    # Initialize logger
    logger = PipelineLogger(PROCESSING_LOG)
    logger.log("Pipeline started")
    
    # Load configuration
    config = load_config()
    threshold = config.get('similarity_threshold', 0.75)
    batch_size = config.get('batch_size', 32)
    
    logger.log(f"Configuration: threshold={threshold}, batch_size={batch_size}")
    print(f"\n⚙️ Config: threshold={threshold}, batch_size={batch_size}")
    
    # Initialize caches
    translation_cache = CacheManager(TRANSLATIONS_CACHE)
    embedding_cache = CacheManager(EMBEDDINGS_CACHE)
    
    logger.log(f"Loaded caches: translations={len(translation_cache)}, embeddings={len(embedding_cache)}")
    
    # Stage 1: Load input
    pairs = load_input_pairs(INPUT_FILE, logger)
    malformed_count = 0  # Already logged in load_input_pairs
    
    if not pairs:
        logger.log("No valid pairs to process. Exiting.", "WARNING")
        print("⚠️ No valid pairs to process. Exiting.")
        return
    
    # Stage 2: Translation
    english_texts = [p['en'] for p in pairs]
    hindi_translations = batch_translate(english_texts, translation_cache, logger)
    
    # Store translations in pairs
    for i, translation in enumerate(hindi_translations):
        pairs[i]['hi_translated'] = translation or ""
    
    # Stage 3: Embedding
    original_hindi = [p['hi'] for p in pairs]
    translated_hindi = [p['hi_translated'] for p in pairs]
    
    all_hindi_texts = original_hindi + translated_hindi
    all_embeddings = generate_embeddings(all_hindi_texts, embedding_cache, logger, batch_size)
    
    hi1_embeddings = all_embeddings[:len(pairs)]
    hi2_embeddings = all_embeddings[len(pairs):]
    
    # Stage 4: Similarity computation
    similarities = compare_embeddings(hi1_embeddings, hi2_embeddings, logger)
    
    # Log intermediate stats
    logger.log_stats({
        'total_pairs': len(pairs),
        'translations_completed': sum(1 for t in hindi_translations if t),
        'embeddings_generated': sum(1 for e in all_embeddings if e is not None),
        'avg_similarity': round(np.mean(similarities), 4)
    })
    
    # Stage 5: Write results
    accepted_count, rejected_count = write_results(pairs, similarities, threshold, logger)
    
    # Stage 6: Generate report
    report = generate_summary_report(
        total_pairs=len(pairs),
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        malformed_count=malformed_count,
        translation_cache_size=len(translation_cache),
        embedding_cache_size=len(embedding_cache),
        start_time=start_time,
        logger=logger
    )
    
    print_summary(report)
    logger.log("Pipeline completed successfully")
    
    return report


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\n\n⚠️ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

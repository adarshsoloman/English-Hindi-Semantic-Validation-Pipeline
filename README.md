# English-Hindi Semantic Validation Pipeline

A pipeline to validate English-Hindi sentence pairs by comparing the original Hindi translation with a back-translated Hindi version using semantic similarity.

## 🎯 What It Does

1. Takes English-Hindi sentence pairs as input
2. Translates English → Hindi using Google Translate
3. Compares original Hindi with translated Hindi using embeddings
4. Classifies pairs as **ACCEPTED** (semantically similar) or **REJECTED** (mismatch)

## 📁 Project Structure

```
├── pipeline.py           # Main pipeline script
├── batch_process.py      # Process multiple chunk files
├── colab_pipeline.py     # Google Colab version
├── requirements.txt      # Dependencies
├── config/
│   └── thresholds.json   # Similarity threshold config
└── data/
    └── input_pairs.jsonl # Sample input file
```

## 🚀 Quick Start

### Local Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run on sample data
python pipeline.py

# Process specific chunk
python batch_process.py 001

# Process all chunks
python batch_process.py
```

### Google Colab

1. Upload chunk files to Google Drive: `MyDrive/semantic_validation/input/`
2. Copy `colab_pipeline.py` content into a Colab cell
3. Run!

## 📊 Input Format

JSONL file with `english` and `hindi` fields:
```json
{"english": "Hello world", "hindi": "नमस्ते दुनिया"}
{"english": "Good morning", "hindi": "सुप्रभात"}
```

## ⚙️ Configuration

Edit `config/thresholds.json`:
```json
{
  "similarity_threshold": 0.75,
  "batch_size": 32
}
```

## 📈 Output

- `*_accepted.jsonl` - Validated pairs (similarity ≥ threshold)
- `*_rejected.jsonl` - Mismatched pairs (similarity < threshold)
- `reports/summary_report.json` - Processing statistics

## 🔧 Models Used

- **Translation**: Google Translate (via `googletrans`)
- **Embeddings**: `l3cube-pune/hindi-sentence-similarity-sbert`

## 📜 License

MIT

# 🧬 DNA Mutation Classifier — ClinVar

A machine learning project that classifies DNA mutations as **Pathogenic** (harmful) or **Benign** (harmless) using real-world data from NCBI's ClinVar database. Built as an interactive science experiment for a middle school science symposium.

## Project Idea

Every person's DNA contains millions of small differences (mutations) compared to a "reference" genome. Some of these mutations cause diseases — those are called **Pathogenic**. Most are harmless — those are called **Benign**. Scientists at hospitals and labs around the world test patients' DNA and report their findings to a public database called [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/).

**The question this project answers:** Can a computer learn to predict whether a DNA mutation is harmful or harmless, just by looking at a few basic characteristics of the mutation?

**The answer:** Yes! Using a machine learning algorithm called a Random Forest, we trained a model on nearly 2 million real clinical reports and achieved ~79% accuracy. The model learns patterns like:
- Mutations that many labs have independently reported tend to be Benign (they're common and well-studied)
- Certain types of mutations (like large insertions or deletions) are more likely to be Pathogenic
- Some chromosomes have more disease-causing mutations than others

The project is deployed as an interactive demo where anyone can build a DNA sequence by clicking A/T/C/G buttons and instantly see whether the AI thinks it's harmful or harmless — making genomics accessible and fun for a middle school audience.

## Implementation Overview

This project demonstrates how machine learning can be applied to genomics. A Random Forest model is trained on nearly 2 million clinically reported genetic variants from ClinVar, then deployed as an interactive app where users can build DNA sequences and get real-time predictions.

### How It Works

1. **Training Data**: The model learns from the [NCBI ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) database — a public archive where hospitals and labs report whether DNA mutations cause disease.
2. **Features Used**:
   - **Variant Type** — The kind of mutation (e.g., single nucleotide variant, deletion, insertion, indel)
   - **Chromosome** — Which chromosome (1–22, X, Y) the mutation is on
   - **Length** — How many DNA bases are affected
   - **NumberSubmitters** — How many labs independently reported this variant (more submitters = better studied = more likely benign)
3. **Model**: Random Forest Classifier with 200 decision trees (~79% accuracy)
4. **Interactive Demo**: Users click A/T/C/G buttons to build a DNA sequence, and the model predicts whether it's harmful or harmless

## Files

| File | Description |
|------|-------------|
| `dna_mutation_classifier.ipynb` | Complete Jupyter notebook — data loading, training, evaluation, and Gradio interactive UI |
| `app.py` | Standalone Streamlit web app for the demo (uses saved model files) |

## Setup

### Prerequisites

- Python 3.8+
- Anaconda (recommended) or pip

### Install Dependencies

```bash
pip install pandas scikit-learn matplotlib seaborn gradio streamlit joblib
```

### Get the Dataset

Download from NCBI:
```bash
wget https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
gunzip variant_summary.txt.gz
```

Place `variant_summary.txt` in this folder.

## Running

### Option 1: Jupyter Notebook (Gradio UI)

```bash
jupyter notebook dna_mutation_classifier.ipynb
```

Run all cells top to bottom. The last cell launches an interactive Gradio interface where users click A/T/C/G buttons to build sequences and predict mutations.

### Option 2: Streamlit App

First run the notebook to generate the model files (`dna_model.pkl`, `le_type.pkl`, `le_chrom.pkl`, `le_label.pkl`), then:

```bash
streamlit run app.py
```

## Implementation Details

### Data Pipeline (Notebook Steps 1–4)

1. Load `variant_summary.txt` (~9M rows, 43 columns)
2. Filter to GRCh38 assembly only (avoid duplicates)
3. Simplify clinical significance labels to binary: Pathogenic vs Benign
4. Encode categorical features (Type, Chromosome) using LabelEncoder
5. Compute mutation Length from Start/Stop positions

### Model Training (Step 5)

- Algorithm: `RandomForestClassifier(n_estimators=200, random_state=42)`
- Train/test split: 80/20
- Accuracy: ~79%
- Key insight: `NumberSubmitters` and `Length` are the most important features

### Interactive Demo (Steps 9–10)

The Gradio UI lets users build DNA sequences by clicking base buttons. The app automatically derives model features from the sequence:

- **Variant Type**: Derived from sequence length + base composition
  - 1–3 bases → single nucleotide variant
  - 4–5 bases → Deletion (if all same base) or Insertion
  - 6–10 bases → varies by AT/GC content (Deletion, Insertion, or SNV)
  - 11–50 bases → varies by AT/GC content (Deletion, Insertion, or Indel)
  - 50+ bases → Duplication

- **Chromosome**: Mapped deterministically from GC content ratio

- **NumberSubmitters**: Derived from sequence characteristics
  - Higher AT content → more submitters (common, well-studied variants → Benign)
  - Higher GC content → fewer submitters (rarer variants → Pathogenic)
  - Shorter sequences get a bonus (common variants)
  - Sequences starting with G or C get a penalty
  - Formula: `max(1, int(at_ratio * 8) + 1 + length_factor - gc_start_penalty)`

This ensures random button clicking produces a realistic mix of both Benign and Pathogenic predictions (~40-60% split).

## Testing

### Model Evaluation

The notebook includes:
- Classification report (precision, recall, F1 for each class)
- Confusion matrix visualization
- Feature importance chart

### Prediction Balance Test

To verify the interactive demo produces balanced results:

```python
import random

results = {"Benign": 0, "Pathogenic": 0}
for _ in range(30):
    n = random.randint(3, 25)
    seq = "".join(random.choices("ATCG", k=n))
    label = predict_from_seq(seq)  # returns Benign or Pathogenic
    results[label] += 1

print(results)
# Expected: roughly 40-60% Benign, 40-60% Pathogenic
```

### Key Test Cases

| Sequence | Expected Tendency | Why |
|----------|-------------------|-----|
| `A` or `AATT` | Benign | Short, AT-rich → high submitters |
| `GCGCGCGCGCGCGCGC` | Pathogenic | Long, GC-rich → low submitters |
| `ATATATATAT` | Benign | AT-rich → high submitters |
| `GCTAGCTAGCTAGCTA` | Pathogenic | Mixed but GC-start, longer → low submitters |
| Random 5–15 bases | Mixed | Depends on composition |

## Science Symposium Demo Tips

1. **Start simple**: Click just 1 base (A) → always Benign (single nucleotide, high submitters)
2. **Build up**: Click 5–10 random bases → could go either way
3. **Show the pattern**: AT-heavy sequences (lots of red/blue) tend Benign; GC-heavy (lots of green/yellow) tend Pathogenic
4. **Explain why**: "Mutations that many scientists have studied (high submitters) are usually harmless — they're common in the population. Rare mutations that fewer labs have seen are more likely to cause disease."
5. **Use Randomize**: Quick way to show variety in predictions

## Credits

- **Dataset**: [NCBI ClinVar](https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/)
- **Model**: scikit-learn Random Forest
- **UI**: Gradio (notebook) / Streamlit (standalone app)
- **Visualization**: matplotlib (DNA double helix)

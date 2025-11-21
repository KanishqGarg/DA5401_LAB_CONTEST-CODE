README — DA5401 pipeline

Short: This notebook/script builds an ensemble pipeline to predict a 0–10 “fitness” score for prompt–response pairs against metric definitions. It combines SBERT, TF-IDF, LightGBM, a small MLP, a multiclass LGB, and a minimal HuggingFace cross-encoder, then stacks and applies per-metric bias correction.
Author / Owner: Kanishq Garg (ED22B051)

Files & entry point

The provided code snippet is the main runnable pipeline (designed as a single Kaggle / notebook cell). It expects these input files in BASE_INPUT (default: /kaggle/input/da5401-dataset):

train_data.json — training examples (contains score).

test_data.json — test examples (no score).

metric_names.json — list of metric names (used as index).

metric_name_embeddings.npy (optional) — per-metric embeddings; if missing, small random vectors are used.

sample_submission.csv (optional) — fallback for submission formatting.

Artifacts are written to BASE_WORK (default: /kaggle/working).

What the pipeline does (high level)

Optional HF minimal cross-encoder trained on prompt [SEP] response (distilbert regression).

SBERT encoding of combined text (paraphrase-multilingual-mpnet-base-v2) + TF-IDF → TruncatedSVD.

Build pairwise features between metric embeddings and text embeddings (dot, cosine, L1/L2, stats).

Train:

LightGBM regressor (native API).

Small PyTorch MLP on [metric_emb || SBERT || TFIDF_SVD].

LightGBM multiclass (11 classes 0–10) → convert probs to expected value.

Stack OOF predictions with a Ridge regressor.

Per-metric bias correction: James-Stein style shrinkage tuned by grid search (alpha / shrink).

Test-matrix builder: robustly load candidate model predictions, average them, apply per-metric bias, and save final submission(s).

User flags (how to control heavy sections)

At the top of the script toggle these booleans:

RUN_HF_CE_MINIMAL = True        # HuggingFace cross-encoder training (heavy)
RUN_SBERT_PIPELINE = True       # SBERT + TF-IDF + LGB + MLP + stacking (heavy)
RUN_GRID_BIAS = True            # Per-metric bias grid search (cheap/moderate)
RUN_TEST_MATRIX_APPLY = True    # Test-matrix assembly & final submission (cheap)


Set any to False to skip that step (useful for quick debugging).

Required Python packages

Minimum recommended (the script checks and will skip steps if libs missing):

python >= 3.8

numpy, pandas, scikit-learn

lightgbm

torch (PyTorch)

transformers (for HF cross-encoder)

sentence_transformers (SBERT)

tqdm

On Kaggle many of these are preinstalled, but sentence-transformers/transformers download models (internet) unless cached.

How to run

Place inputs in BASE_INPUT (or change BASE_INPUT at the top). Then run the cell as a notebook cell or adapt to a .py script:

# if adapted to a python file
python da5401_pipeline.py


Fast iteration tip: set RUN_HF_CE_MINIMAL=False and RUN_SBERT_PIPELINE=False if you only want to test test-matrix assembly or other light parts.

Important runtime / resource notes

HF cross-encoder and SBERT encoding are the heaviest; use GPU(s).

SBERT encode(..., batch_size=64) can be memory intensive — reduce batch_size if you hit OOM.

TF-IDF is fit on train + test by default (intentional in the notebook) — this introduces slight leakage. For strict evaluation, fit TF-IDF on train only.

If metric_name_embeddings.npy is missing, the code falls back to random embeddings — this reduces reproducibility and may harm performance.

Output files (in BASE_WORK)

hf_ce_test_minimal_v2.csv, hf_ce_test_minimal.csv, cross_encoder_test_preds.csv, hf_ce_test.csv — HF cross-encoder fold-averaged test preds.

submission_da5401_blend.csv — stacked blend before bias correction.

submission_da5401_bias_corrected_best.csv, submission_da5401_bias_corrected.csv — bias-corrected submissions.

submission_da5401_nnls_stacked_bias.csv — final assembled submission from the test-matrix.

train_oof_preds.csv — saved OOF predictions (used by bias grid search).

MLP fold checkpoints: mlp_fold{fold}.pt in BASE_WORK.

Reproducibility checklist

Fix SEED = 42 (already set).

Provide deterministic metric_name_embeddings.npy if possible.

For strictness, change TF-IDF to fit train only (replace all_texts = train_combined + test_combined with train_combined only).

Use GPU for SBERT, HF CE, and MLP.

Save train_oof_preds.csv — required for bias tuning & analysis.

Troubleshooting & tips

Missing libs: The script prints errors and skips the affected steps — install the missing packages or run in an environment where they’re available.

OOM in SBERT: reduce batch_size or use a smaller SBERT model.

Cross-encoder slow: reduce EPOCHS, BATCH_SIZE, or disable with RUN_HF_CE_MINIMAL=False.

Bias map not applied: ensure train_oof_preds.csv exists and the grid search successfully finished.

Where to change hyperparameters

Top of the script / inside corresponding blocks:

SEED, MODEL_NAME, EPOCHS, BATCH_SIZE, LR, N_FOLDS (HF CE)

SBERT_MODEL, SBERT encode batch_size

TF-IDF: sublinear_tf, min_df, ngram_range, max_features

TFIDF_DIM (SVD)

LightGBM params in lgb_tr_params

MLP params: epochs, batch_size, lr, hidden size inside SmallMLP

Suggested improvements

Replace equal averaging for final blend with NNLS or constrained optimization to learn non-negative weights.

Train cross-encoder for more epochs or a stronger model for better semantics.

Calibrate multiclass probabilities (temperature scaling) before computing expected value.

Persist LightGBM models and HF checkpoints to disk for reproducible re-inference.

Hold out some metrics entirely to test unseen-metric generalization.

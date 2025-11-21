# README — DA5401 Pipeline

**Short:**  
This notebook/script builds an ensemble pipeline to predict a 0–10 “fitness” score for prompt–response pairs against metric definitions.  
It combines SBERT, TF-IDF, LightGBM, a small MLP, a multiclass LGB, and a minimal HuggingFace cross-encoder, then stacks and applies per-metric bias correction.

**Author / Owner:**  
**Kanishq Garg (ED22B051)**

---

## Expected Input Files

Place these in `BASE_INPUT` (default: `/kaggle/input/da5401-dataset`):

- `train_data.json`
- `test_data.json`
- `metric_names.json`
- `metric_name_embeddings.npy` *(optional)*
- `sample_submission.csv` *(optional)*

Artifacts will be stored in `BASE_WORK` (default: `/kaggle/working`).

---

## Pipeline Overview

1. **HuggingFace Minimal Cross-Encoder**  
   - Model: `distilbert-base-multilingual-cased`  
   - Regression on `prompt [SEP] response`  
   - GroupKFold by `metric_idx`

2. **SBERT Encoding**  
   - Model: `paraphrase-multilingual-mpnet-base-v2`  
   - Encodes combined text into dense vectors

3. **TF-IDF → TruncatedSVD**  
   - `sublinear_tf=True`, `min_df=2`, n-grams (1,2)  
   - Reduced to 64 dimensions

4. **Pairwise Features**  
   - dot, cosine, L1/L2, mean/std of elementwise operations  
   - simple text features (lengths, ratios, language flags)

5. **Models Trained**
   - LightGBM regressor  
   - LightGBM multiclass (0–10 classes → expected value)  
   - PyTorch MLP  
   - HuggingFace cross-encoder (optional)

6. **Stacking**
   - Ridge regression on OOF:
     ```
     [oof_lgb, oof_mlp, oof_clf_expected]
     ```

7. **Per-Metric Bias Correction**
   - James–Stein shrinkage  
   - Grid search over `(alpha, shrink)`  
   - Applied to test predictions

8. **Robust Test-Matrix Builder**
   - Loads predictions from many file candidates  
   - Aligns by `ID`  
   - Applies averaging + bias correction  
   - Creates final submission

---

## User Flags (Control Heavy Steps)

At top of script:

```python
RUN_HF_CE_MINIMAL = True        # heavy cross-encoder
RUN_SBERT_PIPELINE = True       # SBERT, TF-IDF, LGB, MLP
RUN_GRID_BIAS = True
RUN_TEST_MATRIX_APPLY = True

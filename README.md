# Detecting Parkinson's disease from smartwatch sensors

Can a smartwatch tell Parkinson's disease (PD) apart from healthy movement, and from other
movement disorders that look similar? This project compares a 1D CNN on raw wrist signals,
embeddings from THORPE (a wrist-accelerometer foundation model), and hand-built gyroscope
features on the public PADS dataset.

Built during an AI/ML internship at Jeani Health. The full write-up is in
[docs/writeup.pdf](docs/writeup.pdf).

## Status

This repo holds the trained models, extracted features and saved scores. The original
training code was lost and is being rebuilt.

## Data

[PADS](https://doi.org/10.13026/m0w9-zx22) has accelerometer and gyroscope recordings from
both wrists of 469 people doing 11 short tasks: 276 with PD, 79 healthy controls (HC) and 114
with other movement disorders (DD), such as essential tremor. The raw recordings are not
included here.

## Approach

| Input | What it adds |
| --- | --- |
| 1D CNN | Four convolution blocks over six channels (accelerometer and gyroscope) |
| THORPE | A 1,024-number embedding of each accelerometer recording |
| Gyroscope features | 67 features, including power in the tremor frequency band |

Everything is tested with 5-fold cross-validation grouped by person, so nobody appears in
both training and testing.

## Results

Balanced accuracy, averaged over the five folds, from the scores saved in the checkpoints:

| Model | PD vs. HC | PD vs. DD |
| --- | --- | --- |
| CNN | 0.820 | 0.688 |
| CNN + THORPE | **0.859** | 0.684 |
| CNN + gyroscope | 0.849 | **0.690** |
| All three | 0.825 | 0.677 |

These are single runs (seed 0 where seeds were saved). Averaging predictions from three
seeds, the write-up reports 0.882 for PD vs. HC (CNN + THORPE) and 0.748 for PD vs. DD
(CNN + gyroscope). Those two ensemble scores have not been recalculated from the checkpoints
yet.

For comparison, the [PADS paper](https://doi.org/10.1038/s41531-023-00625-7) reports:

| Input | PD vs. HC | PD vs. DD |
| --- | --- | --- |
| Smartwatch only | 0.790 | 0.692 |
| Smartwatch + questionnaire | 0.912 | 0.724 |

This project uses smartwatch data only.

## Limitations

- The checkpoints appear to have been picked by their best score on the test fold, which would
  make these results optimistic. The paper used stricter nested cross-validation.
- Everything comes from one dataset, and scores vary by about 0.02 to 0.06 between folds.
- This is a research project, not a diagnostic tool.

**Corrections to the write-up:** it says the paper did not use the questionnaire and that its
0.912 came from a CNN. The paper's best scores combine smartwatch and questionnaire data, and
its deep learning models were left out of its results for underperforming. The write-up also
lists 0.65 for the CNN alone on PD vs. DD, while the saved checkpoints average 0.688.

## Files

| Path | Contents |
| --- | --- |
| `artifacts/cnn_checkpoints/` | Per-recording models for each task, input, fold and seed |
| `artifacts/cnn_phase2_checkpoints/`, `artifacts/cnn_subj_checkpoints/` | Per-person models, which did worse |
| `artifacts/embeddings.parquet` | THORPE embeddings for 10,318 recordings |
| `artifacts/gyro_features.parquet` | Gyroscope features for the same recordings |
| `results/fold_scores.csv` | Score of every checkpoint |

To rebuild the score table:

```bash
pip install -r requirements.txt
python summarize_checkpoints.py
```

## License and citation

The features are derived from PADS, which is licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so they are shared
under the same terms: credit the source, non-commercial use only.

> Varghese, J., Brenner, A., Plagwitz, L., van Alen, C., Fujarski, M., & Warnecke, T. (2024).
> PADS - Parkinsons Disease Smartwatch dataset (version 1.0.0). PhysioNet.
> https://doi.org/10.13026/m0w9-zx22

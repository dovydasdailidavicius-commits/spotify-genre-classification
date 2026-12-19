# Music genre recognition from Spotify audio features

Final project for the module **P170M121 Data Science Project** (Kaunas University of Technology).
Author: Dovydas Dailidavičius. Lecturer: Karolina Armonaitė.

## Question

How well can the genre of a song (EDM, Latin, pop, R&B, rap or rock) be recognised from ten audio
features calculated by Spotify, and does it help to model how the features vary together?

## Data

- Source: [TidyTuesday, 21 January 2020](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-21),
  collected from the Spotify Web API with the `spotifyr` R package.
- 32,833 rows (a song in a playlist) and 23 columns: text, categories, dates and numbers.
- The raw file is **not** stored in this repository. Notebook 01 downloads it and checks its SHA-256 checksum.

After cleaning, 24,539 unique songs remain (songs that belong to several genres and repeated releases of the
same song are removed). They are split into a training part (80%, 19,631 songs) and a test part (20%, 4,908 songs).

## Methods

| Stage (CRISP-DM) | What is done |
|---|---|
| Data preparation | duplicates and ambiguous songs removed, `log10(x + c)` for skewed features, stratified split |
| Exploration | genre profiles, one-way ANOVA (F and eta squared), correlations, PCA (eigenvalues and loadings) |
| Model 1 | Bayes classifier with normal distributions: Gaussian Naive Bayes, LDA and QDA |
| Model 2 | k-nearest neighbours with standardized features, k chosen by 5-fold cross-validation |
| Evaluation | accuracy, macro precision / recall / F1, log loss, confusion matrix, McNemar test |

## Results on the test songs

| Model | Accuracy | Macro F1 | Log loss |
|---|---|---|---|
| Baseline (always "rap") | 19.4% | 0.054 | 1.786 |
| Gaussian Naive Bayes | 47.3% | 0.456 | 1.506 |
| LDA | 46.9% | 0.454 | 1.393 |
| QDA | 51.2% | 0.496 | 1.400 |
| KNN, k = 51 | **53.1%** | **0.516** | **1.392** |

- QDA is better than Naive Bayes (McNemar chi-squared = 43.0, p < 0.001): the features are correlated,
  and differently in each genre.
- KNN is slightly but significantly better than QDA (chi-squared = 11.6, p < 0.001).
- EDM (73%), rap (65%) and rock (59%) are recognised well, pop only in 30% of cases.

## Repository structure

```
notebooks/
  01_data_preparation.ipynb      download, cleaning, train/test split
  02_exploratory_analysis.ipynb  genre profiles, ANOVA, log transformation, correlations, PCA
  03_gaussian_classifiers.ipynb  GNB, LDA, QDA, a worked example by hand, McNemar test
  04_knn_and_comparison.ipynb    KNN, choice of k, PCA components, final comparison
  05_live_demo.ipynb             live demo for the presentation: predicts the genre of a chosen test song
figures/                         all figures used in the report
results/                         all result tables (CSV)
data/                            created by notebook 01 (not in git)
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order, 01 to 04, from the `notebooks` folder. Notebook 05 is a live demo: it trains the two final
models in about a second and shows the genre probabilities for any test song, for example `predict_song("Paradise City")`. Notebook 01 needs an internet connection
once, to download the data. All random steps use `random_state=42`, so the results are reproducible.
Tested with Python 3.11 and 3.13.

## Data licence

The data come from the Spotify Web API through the TidyTuesday project and are used here for
education only. They are not redistributed in this repository.

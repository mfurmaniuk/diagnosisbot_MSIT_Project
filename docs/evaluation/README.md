# Symptom model evaluation

Reproduce with `.venv/Scripts/python.exe src/evaluate_symptom_model.py` (about 40 seconds). It rewrites the CSV files here; this page is written by hand.

## The dataset is much smaller than it looks

`Training.csv` has 4,920 rows but only 304 distinct ones (5 to 10 per disease), and all 41 rows of `Testing.csv` also appear in it. Accuracy measured on either file only shows memorization. Each row is also close to the disease's complete symptom list, while people usually type two or three symptoms.

## Method

- Remove duplicates, then split 60/20/20 into training, validation and test, stratified by disease. Repeat for three seeds and average.
- Score each test row with 1, 2, 3, 4 or all of its symptoms, drawing the partial lists at random 10 times.
- Compare the old training (repeated full lists) with three models trained on random partial lists.

## Results on the test rows

| Symptoms given | Model | Accuracy | Top-3 accuracy | Macro F1 | Calibration error | Wrong at 90%+ confidence |
|---|---|---|---|---|---|---|
| 2 | Neural net, old training | 67% | 85% | 0.69 | 0.15 | 5.8% |
| 2 | **Neural net, partial lists (used)** | 77% | 95% | 0.80 | 0.04 | 0.8% |
| 2 | Gradient-boosted trees | 76% | 93% | 0.78 | 0.05 | 0.2% |
| 2 | Naive Bayes | 77% | 95% | 0.79 | 0.06 | 0.3% |
| 3 | Neural net, old training | 83% | 95% | 0.85 | 0.09 | 5.7% |
| 3 | **Neural net, partial lists (used)** | 91% | 99% | 0.92 | 0.03 | 0.2% |
| 3 | Gradient-boosted trees | 89% | 99% | 0.90 | 0.04 | 0.3% |
| 3 | Naive Bayes | 92% | 99% | 0.93 | 0.03 | 0.2% |

With a single symptom every model is right only 42 to 44% of the time. With all symptoms every model reaches 100%, which says more about the data than the models.

## Conclusions

- **Training on partial lists matters; the model type does not.** The three model types differ by less than the variation between splits (up to 6 points). The neural net stays because it is well calibrated and already integrated.
- **The bot names one disease only at 80% confidence or more.** Below that it lists the top three.
- **Weakest diseases (three symptoms):** Hepatitis D (F1 0.51), Chronic cholestasis (0.59), Hepatitis A (0.75) and Jaundice (0.75). They share most of their symptoms. See `per_class_f1.csv` and `confusion_matrix.csv`.

## What these numbers do not show

- They measure how well a model recovers this synthetic dataset, not medical accuracy.
- Partial lists are random. Real people mention the most noticeable symptoms first.
- The data has no information on how common a disease is; all 41 count as equally likely. That is why "headache and vomiting" still ranks brain hemorrhage first, at about 60%.

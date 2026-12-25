# Heart disease risk screening with a stacked ensemble

Code for *Early Detection and Severity Analysis of Lifestyle Diseases Using Stacked Ensemble Learning*
by Harshita Singh, Rasika Gupta and Krishna Mishra (NIET).

Logistic Regression, Decision Tree (depth 5) and Random Forest (100 trees), combined by a Logistic Regression meta-learner.

## Run it

    pip install -r requirements.txt
    python train.py          # downloads the data, prints metrics, writes docs/model.json
    python -m http.server -d docs 8000

Open http://localhost:8000. If the download fails, get `processed.cleveland.data` from the UCI
Heart Disease dataset page and put it in `data/`.

## Put it on GitHub Pages

1. Run `python train.py` first, so `docs/model.json` exists.
2. Upload this whole folder to a new repository.
3. Go to Settings, Pages, choose "Deploy from a branch", then branch `main` and folder `/docs`.

## Notes

- Rows with missing values are removed. The target is binary (0 = no disease, 1-4 = disease).
- Low (<35%), Moderate (35-65%) and High (>=65%) are chosen bands on the model score, not a validated severity scale.
- Suggestions are simple rules on the entered readings.
- Report the metrics that `train.py` prints. They may differ from the paper.
- Educational use only. Not for diagnosis or treatment.

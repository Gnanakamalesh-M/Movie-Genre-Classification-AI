# Movie Genre Classification AI

A multilingual NLP project that predicts one or more movie genres from a plot description.

## Languages
- **Python**: dataset loading, TF-IDF + One-vs-Rest Logistic Regression training, evaluation, model export and CLI prediction.
- **Java, JavaScript, C++, R, C#**: independent inference implementations that load the same portable model bundle exported by Python.

This design keeps predictions consistent across languages while implementing tokenization, TF-IDF scoring and classification separately in each language. Training is currently centralized in Python; language-specific training pipelines are a planned extension, not claimed as implemented.

## Dataset
Use the IMDb Genre Classification Dataset (`train_data.txt`, `test_data.txt`, and optionally `test_data_solution.txt`). The expected training row format is:

`ID ::: TITLE ::: GENRE ::: DESCRIPTION`

Place `train_data.txt` in `data/`. The parser handles the `:::` delimiter and descriptions containing punctuation. Dataset files are intentionally excluded from Git.

Dataset page: https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb

## Quick start (Python)

```bash
cd python
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --data ../data/train_data.txt --model ../models/model.json
python src/predict.py --model ../models/model.json
```

Training creates `models/model.json` and evaluation metrics in `results/metrics.json`. It uses a stratified holdout split where possible and reports micro/macro F1, precision, recall and subset accuracy. Since this dataset commonly contains one primary genre per row, the baseline treats each row's genre field as a single label. If your copy contains comma-separated multi-label targets, use `--multi-label`.

## Run inference in other languages
Train/export the model with Python first, then:

- Java: `cd java && mvn package && mvn exec:java -Dexec.args="../models/model.json \"A detective investigates a series of mysterious murders.\""`
- JavaScript: open `javascript/index.html` in a browser (serve the repository with a local HTTP server if the browser blocks JSON fetches).
- C++: see `cpp/README.md` (requires CMake and nlohmann/json).
- R: `Rscript r/predict.R models/model.json "A detective investigates a series of mysterious murders."`
- C#: `cd csharp && dotnet run -- ../models/model.json "A detective investigates a series of mysterious murders."`

## Model bundle format
`model.json` contains the fitted TF-IDF vocabulary, IDF values, feature settings, class labels, logistic-regression coefficients and intercepts. It is a portable inference artifact, not a serialized Python object.

## Important evaluation note
Do not report accuracy or F1 until you have run training on the actual dataset. Results depend on the dataset version, split and configuration. The repository starts with no fabricated performance claims.

## Repository layout

```text
Movie-Genre-Classification-AI/
├── data/                 # Put dataset here (not committed)
├── models/               # Exported model bundle (not committed by default)
├── results/              # Evaluation metrics
├── python/src/           # Training, evaluation, prediction, export
├── java/                 # Java inference
├── javascript/           # Browser inference demo
├── cpp/                  # C++ inference
├── r/                    # R inference
├── csharp/               # C# inference
├── .gitignore
└── README.md
```

## Roadmap
- [x] Python baseline training and portable model export
- [x] Six-language inference scaffold
- [ ] Run full training and record real metrics
- [ ] Add automated tests and CI
- [ ] Add language-specific training pipelines
- [ ] Deploy the browser demo

## License
Code: MIT. Dataset rights and terms remain with the dataset provider; do not redistribute dataset files without checking its license.

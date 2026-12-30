# Movie Genre Classification AI

A machine-learning project that predicts a movie's genre from its title and plot description using **TF-IDF text features** and a **Linear Support Vector Classifier (LinearSVC)**.

The project includes a Python training and evaluation pipeline, a command-line prediction interface, and implementation folders for Java, JavaScript, C++, C#, and R.

## Highlights

* Classifies movie plot descriptions into one of the dataset's genre categories.
* Uses TF-IDF features to represent text.
* Uses LinearSVC for genre prediction.
* Supports ranked genre suggestions (Top-3).
* Includes scripts for training, prediction, evaluation, benchmarking, and error analysis.
* Keeps model versions and evaluation outputs separate so experiments can be compared.

## Latest reported results — V7

The following results were reported from the V7 run on the project's official test set:

|Metric|Result|
|-|-:|
|Accuracy|**61.76%**|
|Macro precision|42.81%|
|Macro recall|42.67%|
|Macro F1|**42.13%**|
|Weighted F1|**60.94%**|
|Top-3 accuracy|**83.37%**|

These are the results of the current V7 experiment, not a guarantee that every language implementation produces identical predictions.

## Repository structure

```text
Movie-Genre-Classification-AI/
├── cpp/                 # C++ implementation
├── csharp/              # C# implementation
├── data/                # Local dataset files (not tracked)
├── java/                # Java implementation
├── javascript/          # Browser-based JavaScript implementation
├── models/              # Trained model files (not tracked by default)
├── python/
│   ├── src/
│   │   ├── train.py
│   │   ├── predict.py
│   │   ├── evaluate.py
│   │   ├── analyze\_errors.py
│   │   ├── benchmark.py
│   │   └── tune\_svm.py
│   ├── compare.py
│   └── requirements.txt
├── r/                   # R prediction implementation
├── results/             # Evaluation outputs (not tracked by default)
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

## Dataset

This project uses the IMDb Genre Classification dataset from Kaggle:

[Genre Classification Dataset IMDb](https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb)

The text files use this record format:

```text
ID ::: TITLE ::: GENRE ::: DESCRIPTION
```

Download the dataset from Kaggle and place the required files in the local `data/` directory. The dataset is intentionally excluded from this Git repository.

Expected files used by the Python workflow:

```text
data/
├── train\_data.txt
└── test\_data\_solution.txt
```

## Python setup

Python 3.10 or newer is recommended.

From the repository root:

```bash
cd python
python -m venv .venv
```

Activate the environment:

**Windows CMD**

```bat
.venv\\Scripts\\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the model

From the `python/` directory:

```bash
python src/train.py
```

The training script saves the trained model and metrics under the repository's `models/` and `results/` directories. Check the training script's configuration and console output for the exact versioned filenames.

## Predict a movie genre

From the `python/` directory:

```bash
python src/predict.py
```

When prompted, enter a movie title and plot description. The program returns the highest-ranked genre suggestions.

Example input:

```text
The Dark Knight. Batman fights the Joker, a dangerous criminal who threatens Gotham City.
```

**Note:** LinearSVC decision scores are ranking scores, not calibrated probabilities.

## Evaluate the model

From the `python/` directory, the V7 evaluation command is:

```bash
python src/evaluate.py --model ../models/model\_svm\_v7.json --data ../data/test\_data\_solution.txt --output ../results/test\_metrics\_svm\_v7.json
```

The evaluation script reports accuracy, precision, recall, F1 scores, and Top-3 accuracy, and writes detailed metrics to the output JSON file.

## Experiments

Multiple model versions were trained during development. The V7 experiment is the latest reported version in this README. Earlier versions are retained locally for comparison where available.

## Data, model, and result files

The `.gitignore` file excludes the dataset, trained model artifacts, and generated result files by default. This keeps the source repository smaller and avoids redistributing the Kaggle dataset.

If you want to publish a trained model, first check its file size and the dataset's terms. For large model files, use Git LFS or attach the model to a GitHub Release rather than committing it as an ordinary Git file.

## Current scope and limitations

* This is a text-based, single-label genre classification project.
* Performance varies by genre; rare genres are harder to classify because the dataset is imbalanced.
* Top-3 accuracy measures whether the correct genre appears among the three highest-ranked predictions.
* The V7 metrics above are from the Python model evaluation. Cross-language parity should be tested separately before claiming identical results across implementations.

## License

See [LICENSE](LICENSE) for the repository's license. The dataset remains subject to its original Kaggle terms and is not included in this repository.





\## Download trained model



Download the latest V7 trained model:



\[Download model\_svm\_v7.json](https://github.com/Gnanakamalesh-M/Movie-Genre-Classification-AI/releases/download/v7.0/model\_svm\_v7.json)



\## V7 Performance



| Metric | Score |

|---|---:|

| Accuracy | 61.76% |

| Macro Precision | 42.81% |

| Macro Recall | 42.67% |

| Macro F1 | 42.13% |

| Weighted F1 | 60.94% |

| Top-3 Accuracy | 83.37% |




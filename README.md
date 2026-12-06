[4_README_ml-algorithms-practice.md](https://github.com/user-attachments/files/35932068/4_README_ml-algorithms-practice.md)
# Machine Learning Algorithms Practice: KNN and Random Forest

Hands-on implementations of two core ML algorithms with scikit-learn, each tested on a **classification** and a **regression** dataset. The focus is on understanding *why* results change: effect of scaling, K, number of trees, depth, and split criteria.

![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E) ![Python](https://img.shields.io/badge/Python-3.x-blue)

## What's Inside
| Notebook | Algorithm | Datasets |
|---|---|---|
| `KNN_Assignment_Sunil_Nagar.ipynb` | K-Nearest Neighbors | Wine (classification), California Housing (regression) |
| `Random_Forest_Assignment.ipynb` | Random Forest | Digits (classification), California Housing (regression) |

## Tools Used
Python, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

## Results at a Glance
| Model | Dataset | Result |
|---|---|---|
| KNN Classifier (K=3, scaled) | Wine (178 samples, 13 features, 3 classes) | **97.22% accuracy** (35/36 test samples) |
| KNN Regressor | California Housing | MAE 0.446, RMSE 0.658, R² 0.670 |
| Random Forest Classifier (100 trees) | Digits (1,797 images, 64 features, 10 classes) | **96.11% accuracy**, 97.22% with 500 trees |
| Random Forest Regressor | California Housing | MAE 0.328, RMSE 0.505, R² **0.805** |

(California Housing prices are in units of $100,000, so a 0.33 MAE is about $33,000.)

## Key Learnings from the Experiments

### KNN
- **Feature scaling is critical.** Accuracy jumped from **75%** (no scaling) to **97.2%** (StandardScaler), because large-valued features like `proline` dominate the distance otherwise.
- **Choice of K:** test accuracy fluctuated between 94% and 100% for different K values. Since a 36-sample test set is noisy, I used **5-fold cross-validation**, which picked **K = 17** (97.9% CV accuracy).
- Manhattan, Euclidean and Minkowski (p=3) distances gave the same accuracy on this data.

### Random Forest
- **More trees help, with diminishing returns:** 93.6% (10 trees) to 96.1% (100) to 97.2% (500).
- **Depth matters:** accuracy rose from 80.6% (depth 2) to 96.4% (depth 8), then flattened.
- **Entropy beat Gini** on this split (97.5% vs 96.1%).
- **Hardest digit is 8** (about 86% per-class accuracy); digits 5 and 7 were predicted perfectly.
- **OOB score = 0.970**, which closely matches test accuracy, so it works as a built-in validation.
- Random Forest **does not need feature scaling** (96.1% vs 96.4% is a one-sample difference).

## How to Run
```bash
git clone https://github.com/DHAKHAD/ml-algorithms-practice.git
cd ml-algorithms-practice
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook
```
All datasets load directly from scikit-learn, so no extra files are needed.

## Repository Structure
```
ml-algorithms-practice/
├── README.md
├── knn/KNN_Assignment_Sunil_Nagar.ipynb
├── random-forest/Random_Forest_Assignment.ipynb
└── images/
```

## Author
**Sunil Nagar** | [LinkedIn](https://www.linkedin.com/in/sunil-nagar-7775s/) | [GitHub](https://github.com/DHAKHAD)

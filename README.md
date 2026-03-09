# 🚢 Titanic Survival — Decision Tree from Scratch

A from-scratch implementation of core Decision Tree mechanics applied to the Titanic dataset. Rather than using `sklearn`, this project manually implements **Gini Impurity** and **Information Gain** to evaluate which passenger features best predict survival — building the mathematical foundation that sits underneath every decision tree classifier.

-----

## 📸 Sample Output

```
=== Gini Impurity ===
Females:     0.3132
Males:       0.3156
Upper Class: 0.3750

=== Information Gain ===
Sex Split:   0.1363
Class Split: 0.0420

→ Sex is the stronger predictor of survival.
```

-----

## 🧠 What This Implements

### Gini Impurity

Measures how “mixed” a subset is with respect to survival outcome:

$$G = 1 - (p_{\text{survived}}^2 + p_{\text{died}}^2)$$

A Gini of `0.0` means the subset is perfectly pure (everyone survived or no one did).  
A Gini of `0.5` is maximum impurity (50/50 split).

### Information Gain

Measures how much a given split reduces impurity:

$$\text{Gain} = G_{\text{parent}} - \left( w_L \cdot G_L + w_R \cdot G_R \right)$$

Where $w_L$ and $w_R$ are the proportional sizes of the left and right child nodes. Higher gain = better split.

### Splits Evaluated

|Split    |Left Child     |Right Child|
|---------|---------------|-----------|
|**Sex**  |Female         |Male       |
|**Class**|1st + 2nd class|3rd class  |

-----

## 🗂️ Project Structure

```
titanic-decision-tree/
├── titanic_gini.py          # Core implementation
├── Titanic-Dataset.csv      # Dataset (see setup below)
├── requirements.txt
├── .gitignore
└── README.md
```

-----

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
git clone https://github.com/HtetMyatAungg/titanic-decision-tree.git
cd titanic-decision-tree
pip install -r requirements.txt
```

### Dataset

Download `Titanic-Dataset.csv` from [Kaggle](https://www.kaggle.com/competitions/titanic/data) and place it in the project root. The file must contain:

|Column    |Description                 |
|----------|----------------------------|
|`Survived`|0 = died, 1 = survived      |
|`Pclass`  |Passenger class (1, 2, or 3)|
|`Sex`     |`male` or `female`          |

### Run

```bash
python titanic_gini.py
```

-----

## ⚙️ Core Functions

### `calculate_gini(data_subset)`

Accepts any list of row tuples and returns the Gini impurity of that subset.

```python
females = [row for row in titanic_data.itertuples() if row.Sex == 'female']
gini = calculate_gini(females)  # → 0.3132
```

### `calculate_sex_split(parent_data, left_child, right_child)`

Returns the information gain from splitting by sex.

```python
gain = calculate_sex_split(all_passengers, females, males)  # → 0.1363
```

### `calculate_class_split(all_passengers, upper_class)`

Returns the information gain from splitting by passenger class (1st+2nd vs 3rd).

```python
gain = calculate_class_split(all_passengers, upper_class)  # → 0.0420
```

-----

## 📊 Key Findings

- **Sex** produces ~3× more information gain than class (`0.136` vs `0.042`), confirming it as the stronger root node split — consistent with the historical “women and children first” evacuation policy
- **Female passengers** had a substantially higher survival rate, yielding lower Gini impurity than males
- **Upper class passengers** (1st + 2nd) show higher survival than 3rd class, but class is a weaker discriminator than sex alone

-----

## 🔭 Potential Extensions

- Recursive tree building to produce a full multi-level decision tree
- Numeric threshold splits (e.g. `Age < 15`, `Fare > 50`) with search over split points
- Comparison against `sklearn.tree.DecisionTreeClassifier` to validate results
- Tree visualisation with `matplotlib` or `graphviz`
- Pruning via min-samples and max-depth constraints to prevent overfitting

-----

## 📄 License

MIT License — see [`LICENSE`](LICENSE)

-----

## 👤 Author

**Henry (Htet Myat Aung)**  
BSc Computer Science (AI) — Royal Holloway, University of London  
[GitHub](https://github.com/HtetMyatAungg) · [LinkedIn](https://linkedin.com/in/htet-myat-aung-4a370932a)

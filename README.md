# Reaction Informatics and Machine Learning

An end-to-end cheminformatics and machine learning project for analysing chemical reactions, extracting reaction templates, studying reaction patterns, comparing predictive models, and demonstrating Bayesian optimization for reaction conditions.

---

## 1. Project Overview

Chemical reaction informatics combines chemistry, computational methods, and machine learning to extract useful information from chemical reaction data.

This project explores how cheminformatics and machine learning techniques can be applied to reaction datasets. It uses the USPTO-50K dataset to study reaction representations, molecular fingerprints, reaction classification, clustering, atom mapping, and reaction template extraction.

It also includes a reactant-only prediction experiment and a small Bayesian optimization demonstration using illustrative Sonogashira reaction-condition data.

The project is organized into independent modules, with generated datasets, model outputs, evaluation summaries, and visualizations stored in separate directories.

### Main objectives

- Preprocess and analyse chemical reaction data.
- Generate molecular and reaction fingerprints.
- Perform reaction classification using machine learning.
- Compare Logistic Regression, Random Forest, and Linear SVM.
- Explore reaction clustering and dimensionality reduction.
- Perform atom mapping using RXNMapper.
- Extract reaction templates from mapped reactions.
- Compare reactant-only prediction with full-reaction classification.
- Demonstrate Bayesian optimization for reaction-condition ranking.
- Generate visualizations and structured result files.

---

## 2. Technologies Used

| Technology | Application |
|---|---|
| Python | Main programming language |
| RDKit | Molecular representations, fingerprints, and chemical analysis |
| RXNMapper | Reaction atom mapping |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations and fingerprint processing |
| Scikit-learn | Machine learning, classification, clustering, and evaluation |
| SciPy | Scientific computing and optimization support |
| Matplotlib | Data visualization |
| Gaussian Process | Surrogate modelling for optimization |
| Jupyter Notebook / VS Code | Development and experimentation |
| Git and GitHub | Version control and project hosting |

---

## 3. Dataset

### USPTO-50K

The main dataset used in this project is USPTO-50K, a chemical reaction dataset containing approximately 50,000 patent-derived reactions.

It provides reaction SMILES and reaction-class information.

The dataset is used for:

- Reaction preprocessing.
- Molecular fingerprint generation.
- Reaction classification.
- Reaction clustering.
- Atom mapping.
- Reaction bond-change analysis.
- Reaction template extraction.

**Important:** USPTO-50K is used for reaction classification and cheminformatics experiments. It does not provide the experimental Sonogashira yield and condition measurements required for a real-world reaction-yield optimization study.

### Additional datasets

**Sample reaction dataset**

A smaller reaction dataset is included for testing and demonstration.

**Sonogashira condition dataset**

The project includes 12 illustrative Sonogashira condition records for demonstrating Gaussian Process modelling and candidate ranking.

These records are demonstration inputs, not a verified experimental dataset.

---

## 4. Project Methodology

The project is divided into nine major modules.

### Module 1: Data Preprocessing

**File:** `src/preprocessing.py`

The preprocessing module prepares reaction data for downstream analysis.

Main activities:

- Load the USPTO-50K dataset.
- Inspect reaction records.
- Handle missing or invalid reaction entries.
- Prepare reaction representations.
- Generate cleaned and sampled datasets.
- Save preprocessing summaries.

Generated outputs include:

- `data/processed/USPTO_50K_cleaned.csv`
- `data/processed/USPTO_1000_sample.csv`
- `data/processed/preprocessing_summary.csv`

### Module 2: Atom Mapping

**File:** `src/atom_mapping.py`

Atom mapping identifies the correspondence between atoms in reactants and products.

RXNMapper is used to generate atom-mapped reaction representations.

The mapping results support subsequent reaction analysis and template extraction.

The sample mapping experiment processed 100 reactions.

Summary:

- Reactions mapped: 100
- Average mapping confidence: approximately 0.7218
- Minimum confidence: approximately 0.1521
- Maximum confidence: approximately 0.998

**Note:** RXNMapper confidence is a model-generated confidence score. It should not be interpreted as the probability that a reaction or mechanism is chemically correct.

### Module 3: Reaction Analysis and Fingerprint Generation

**File:** `src/reaction_analysis.py`

This module analyses chemical reactions and generates numerical representations for machine learning.

Main activities:

- Generate molecular fingerprints.
- Construct reaction fingerprints.
- Analyse reaction classes.
- Identify reaction bond changes.
- Perform dimensionality reduction.
- Apply clustering.
- Generate summary statistics.

The reaction fingerprint representation uses concatenated reactant and product fingerprints with 4,096 features.

Generated outputs include:

- `reaction_fingerprints.npz`
- `reaction_pca_coordinates.csv`
- `reaction_bond_changes.csv`
- `reaction_analysis_summary.csv`
- `class_cluster_distribution.csv`
- `cluster_summary.csv`

### Module 4: Reaction Template Extraction

**File:** `src/reaction_templates.py`

Reaction templates describe local structural changes associated with chemical reactions.

This module uses mapped reactions to identify bond changes and extract local reaction SMARTS representations.

Summary of the extraction experiment:

| Measurement | Result |
|---|---:|
| Reactions with detected bond changes | 75 |
| Templates extracted | 75 |
| Unique templates | 63 |
| Extraction errors | 0 |
| Reactions without detected changes | 25 |

Generated outputs:

- `reaction_templates.csv`
- `template_frequency.csv`
- `template_extraction_summary.csv`
- `template_extraction_errors.csv`

**Limitation:** The extracted templates are local radius-one SMARTS representations around detected bond changes. They are not complete generalized reaction rules or independently chemically validated templates.

### Module 5: Reaction Classification

**File:** `src/reaction_prediction.py`

This module investigates machine learning models for reaction-class classification.

The experiment uses reaction fingerprints generated from reactants and products.

Three machine learning models are evaluated:

1. Logistic Regression
2. Random Forest
3. Linear Support Vector Machine

The dataset is divided into training and testing subsets using an 80:20 stratified split.

The random state is set to 42.

Evaluation metrics:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix
- Classification report

#### Full-reaction classification results

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Logistic Regression | 61.00% | 48.69% |
| Random Forest | 69.50% | 42.64% |
| Linear SVM | 63.50% | 52.30% |

**Observations**

- Random Forest achieved the highest accuracy at 69.50%.
- Linear SVM achieved the highest macro F1-score at 52.30%.
- Logistic Regression provided a baseline for comparison.
- Differences between accuracy and macro F1 indicate that class-wise performance is not uniform.

Generated outputs:

- `reaction_model_comparison.csv`
- `reaction_predictions.csv`
- `confusion_matrix_logistic_regression.png`
- `confusion_matrix_random_forest.png`
- `confusion_matrix_linear_svm.png`
- `reaction_model_comparison.png`

**Important:** This experiment uses both reactant and product information. It is retrospective reaction classification, not prospective prediction from reactants alone.

### Module 6: Reactant-Only Reaction Prediction

**File:** `src/reactant_only_prediction.py`

This module investigates a more realistic prediction setting by using reactant information without product fingerprints.

The objective is to evaluate whether reaction classes can be predicted using reactant-side molecular representations.

Models evaluated:

- Logistic Regression
- Random Forest
- Linear SVM

#### Reactant-only classification results

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Logistic Regression | 56.00% | 41.94% |
| Random Forest | 60.00% | 46.21% |
| Linear SVM | 52.00% | 40.99% |

**Observations**

- Random Forest achieved the highest accuracy and macro F1-score in the reactant-only experiment.
- The reactant-only experiment is more representative of prospective reaction-class prediction.
- Its performance is lower than the best full-reaction accuracy, which is expected because product information is not included.

Generated outputs:

- `reactant_only_fingerprints.npz`
- `reactant_only_predictions.csv`
- `reactant_only_model_comparison.csv`
- `reactant_only_confusion_matrix_logistic_regression.png`
- `reactant_only_confusion_matrix_random_forest.png`
- `reactant_only_confusion_matrix_linear_svm.png`
- `reactant_only_model_comparison.png`

### Module 7: Prediction Experiment Comparison

**File:** `src/compare_prediction_experiments.py`

This module compares the full-reaction and reactant-only prediction experiments.

It provides a direct comparison of the classification performance under two different input settings.

The comparison considers:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score

Generated outputs:

- `prediction_experiment_comparison.csv`
- `prediction_experiment_summary.txt`
- `comparison_accuracy.png`
- `comparison_macro_precision.png`
- `comparison_macro_recall.png`
- `comparison_macro_f1.png`

This comparison helps demonstrate how the choice of molecular input representation influences machine learning performance.

### Module 8: Reaction and Template Visualizations

**File:** `src/template_visualization.py`

This module generates visual summaries of reaction patterns, template frequencies, and classification results.

The visualizations help interpret the outputs of the cheminformatics and machine learning experiments.

Generated visualizations include:

- Reaction class distribution.
- Reaction clustering.
- Cluster distribution.
- Bond-change distribution.
- Top reaction templates.
- Template extraction status.
- Model comparison.

These visualizations are stored in the `results/` directory.

### Module 9: Sonogashira Bayesian Optimization

**File:** `src/sonogashira_bayesian_optimization.py`

This module demonstrates the use of Bayesian optimization for ranking possible Sonogashira reaction conditions.

Bayesian optimization uses a surrogate model to estimate an objective function and identify promising candidate conditions.

The demonstration uses:

- Illustrative Sonogashira condition records.
- Gaussian Process modelling.
- Expected Improvement acquisition.
- Candidate generation.
- Candidate ranking.
- Prediction uncertainty analysis.

The experiment starts with 12 illustrative records and generates 270 candidate conditions for ranking.

Generated outputs:

- `sonogashira_bayesian_candidates.csv`
- `sonogashira_optimization_summary.csv`
- `sonogashira_bayesian_ranking.png`
- `sonogashira_prediction_uncertainty.png`
- `condition_ranking.png`

**Important limitations**

- The 12 input records are illustrative demonstration data.
- The candidate rankings are model-generated estimates.
- The experiment does not use verified laboratory measurements.
- The optimization is not an iterative laboratory-feedback process.
- No new experimental yields are generated or validated.

Therefore, the output demonstrates a computational optimization workflow rather than experimentally validated reaction-condition recommendations.

---

## 5. Overall Project Results

The following table summarizes the main classification experiments.

| Experiment | Best-performing model | Accuracy | Macro F1-score |
|---|---|---:|---:|
| Full reaction fingerprints | Random Forest (accuracy) | 69.50% | 42.64% |
| Full reaction fingerprints | Linear SVM (macro F1) | 63.50% | 52.30% |
| Reactant-only fingerprints | Random Forest | 60.00% | 46.21% |

### Key findings

1. Random Forest achieved the highest accuracy in both classification experiments.
2. Linear SVM achieved the highest macro F1-score in the full-reaction experiment.
3. Reactant-only prediction provides a more realistic prospective classification setting.
4. The full-reaction experiment benefits from the additional product-side information.
5. Class imbalance affects classification performance, particularly for less frequent reaction classes.
6. Reaction clustering and template extraction provide additional ways to explore chemical reaction patterns.
7. Bayesian optimization demonstrates how surrogate modelling can be used to rank candidate reaction conditions.

### Clustering observation

The K-Means clustering experiment produced a silhouette score of approximately -0.0083.

This indicates weak separation between the generated clusters. The clusters should therefore be treated as exploratory groupings rather than clearly separated chemical reaction families.

---

## 6. Visualizations

The project generates multiple figures to support analysis and interpretation.

### Reaction analysis

- Reaction class distribution.
- Reaction clustering.
- Cluster distribution.
- Bond-change distribution.
- Top reaction templates.

### Machine learning

- Model accuracy comparison.
- Macro precision comparison.
- Macro recall comparison.
- Macro F1-score comparison.
- Confusion matrices.
- Reactant-only model comparison.

### Bayesian optimization

- Sonogashira condition ranking.
- Bayesian candidate ranking.
- Prediction uncertainty.

All generated figures are available in the `results/` directory.

---

## 7. Project Structure

```text
reaction_informatics_simple/
│
├── data/
│   ├── raw/
│   │   └── USPTO_50K.csv
│   │
│   ├── processed/
│   │   ├── USPTO_50K_cleaned.csv
│   │   ├── USPTO_1000_sample.csv
│   │   ├── USPTO_atom_mapped.csv
│   │   ├── reaction_fingerprints.npz
│   │   ├── reactant_only_fingerprints.npz
│   │   ├── reaction_templates.csv
│   │   ├── reaction_predictions.csv
│   │   ├── reactant_only_predictions.csv
│   │   ├── reaction_model_comparison.csv
│   │   ├── reactant_only_model_comparison.csv
│   │   ├── prediction_experiment_comparison.csv
│   │   └── other generated analysis files
│   │
│   ├── sample_reactions.csv
│   └── sonogashira_conditions.csv
│
├── src/
│   ├── preprocessing.py
│   ├── atom_mapping.py
│   ├── reaction_analysis.py
│   ├── reaction_templates.py
│   ├── reaction_prediction.py
│   ├── reactant_only_prediction.py
│   ├── compare_prediction_experiments.py
│   ├── template_visualization.py
│   └── sonogashira_bayesian_optimization.py
│
├── results/
│   ├── reaction_class_distribution.png
│   ├── reaction_clustering.png
│   ├── cluster_distribution.png
│   ├── bond_change_distribution.png
│   ├── reaction_model_comparison.png
│   ├── reactant_only_model_comparison.png
│   ├── comparison_accuracy.png
│   ├── comparison_macro_f1.png
│   ├── condition_ranking.png
│   └── other generated figures and summaries
│
├── archive/
│   └── Previous prototype files
│
├── requirements.txt
├── .gitignore
└── README.md
```

The processed data and result files are generated by the project modules. The exact set of generated files may vary depending on the experiments executed.

---

## 8. Installation and Setup

### Prerequisites

- Python 3.11 recommended.
- pip package manager.
- Git.
- Visual Studio Code or another Python development environment.

### Step 1: Clone the repository

```bash
git clone https://github.com/aryamohands25-lab/Reaction-Informatics-and-Machine-Learning.git
```

### Step 2: Navigate to the project folder

```bash
cd Reaction-Informatics-and-Machine-Learning
```

### Step 3: Create a virtual environment

Windows:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

### Step 5: Verify the installation

```bash
python -c "import rdkit, pandas, numpy, sklearn, matplotlib, scipy; print('Dependencies installed successfully')"
```

RXNMapper is also included in the requirements for atom-mapping functionality.

---

## 9. Running the Project

Run the Python modules from the project root directory.

The modules are organized according to the project workflow:

1. Data preprocessing.
2. Atom mapping.
3. Reaction analysis and fingerprint generation.
4. Reaction template extraction.
5. Full-reaction classification.
6. Reactant-only classification.
7. Prediction experiment comparison.
8. Template and result visualization.
9. Sonogashira Bayesian optimization.

Example command:

```bash
python src/preprocessing.py
```

The other modules can be executed using the same pattern, for example:

```bash
python src/reaction_analysis.py
```

```bash
python src/reaction_prediction.py
```

```bash
python src/reactant_only_prediction.py
```

```bash
python src/sonogashira_bayesian_optimization.py
```

Run the modules in the appropriate workflow order because later experiments may depend on processed datasets generated by earlier modules.

---

## 10. Limitations and Future Improvements

### Current limitations

- Classification experiments use a single stratified train/test split.
- Cross-validation and independent external validation have not been performed.
- Reaction-class imbalance affects model performance.
- Rare-class metrics may be unreliable.
- Full-reaction classification uses both reactant and product information and is not a prospective prediction task.
- Reactant-only prediction is limited to the selected sample and experimental setup.
- Reaction templates are local representations and require further chemical validation.
- Clustering shows weak separation.
- Sonogashira optimization uses illustrative records rather than experimentally measured yields.
- Bayesian candidate rankings have not been experimentally validated.

### Future improvements

- Apply stratified cross-validation and more robust model evaluation.
- Investigate class-balancing methods.
- Explore graph neural networks for molecular and reaction representations.
- Evaluate transformer-based reaction representations.
- Improve reaction-template generalization and chemical validation.
- Explore reaction outcome and product prediction.
- Use experimentally validated reaction-condition and yield datasets.
- Perform iterative Bayesian optimization with actual experimental feedback.
- Investigate model explainability and uncertainty calibration.
- Evaluate models on independent reaction datasets.

---

## 11. Conclusion

This project demonstrates an integrated cheminformatics and machine learning workflow for chemical reaction analysis.

It combines reaction preprocessing, molecular fingerprint generation, atom mapping, reaction template extraction, clustering, classification, and Bayesian optimization into a modular Python project.

The comparison between full-reaction and reactant-only classification highlights the importance of input representation when designing reaction prediction systems.

The Bayesian optimization module further demonstrates how machine learning can support the exploration and ranking of possible reaction conditions.

Overall, the project provides a foundation for further work in computational chemistry, cheminformatics, reaction informatics, and AI-assisted chemical research.

---

## Author

**Arya Mohan G**

MSc Data Science and Bio-AI  
School of Digital Sciences  
Digital University of Kerala

**Project:** Reaction Informatics and Machine Learning

**GitHub:** https://github.com/aryamohands25-lab/Reaction-Informatics-and-Machine-Learning

---

*This project is intended for academic and research demonstration. Computational predictions and illustrative optimization results should not be interpreted as experimentally validated chemical recommendations.*
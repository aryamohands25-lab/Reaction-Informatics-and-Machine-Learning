# Reaction Informatics and Machine Learning



### A Cheminformatics Project for Chemical Reaction Analysis, Machine Learning and Bayesian Optimization



![Python](https://img.shields.io/badge/Python-3.11-blue)

![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-green)

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)

![Dataset](https://img.shields.io/badge/Dataset-USPTO--50K-purple)

![Status](https://img.shields.io/badge/Project-Completed-success)



---



## 1. Project Overview



Reaction Informatics and Machine Learning is a computational chemistry project that explores chemical reaction data using cheminformatics, molecular fingerprints, machine learning, atom mapping, reaction-centre analysis and Bayesian optimization techniques.



The project uses the USPTO-50K reaction dataset to investigate reaction classification, molecular similarity, reaction clustering and simplified reaction-template extraction.



It also demonstrates Gaussian Process regression and Expected Improvement to rank candidate conditions for Sonogashira reactions using a small illustrative dataset.



The main objective is to understand how computational methods and machine learning can support the analysis of chemical reactions.



**Project Focus:**

- Chemical reaction data processing

- Molecular fingerprint generation

- Reaction similarity and clustering

- Atom mapping and reaction-centre analysis

- Reaction-class classification

- Machine-learning model comparison

- Bayesian optimization demonstration



---



## 2. Objectives



1. Preprocess and validate chemical reaction data.

2. Generate molecular fingerprints using RDKit.

3. Explore reaction similarity using K-Means clustering.

4. Perform atom mapping using RXNMapper.

5. Identify bond changes between reactants and products.

6. Extract simplified local reaction-centre templates.

7. Build and evaluate machine-learning classification models.

8. Compare reactant-only classification with reactant-plus-product classification.

9. Demonstrate Gaussian Process regression and Expected Improvement for ranking reaction conditions.

10. Visualize and interpret computational results.



---



## 3. Technologies and Tools



| Technology | Application |

|---|---|

| Python | Main programming language |

| RDKit | Molecular representation and fingerprints |

| RXNMapper | Reaction atom mapping |

| Pandas | Dataset processing |

| NumPy | Numerical operations |

| Scikit-learn | Machine learning and clustering |

| Logistic Regression | Reaction classification |

| Random Forest | Reaction classification |

| Linear SVM | Reaction classification |

| K-Means | Reaction clustering |

| PCA | Dimensionality reduction |

| Gaussian Process Regression | Reaction-condition modelling |

| Expected Improvement | Candidate condition ranking |

| SciPy | Scientific computing |

| Matplotlib | Data visualization |



---



## 4. Dataset



### USPTO-50K Reaction Dataset



The primary dataset used in this project is USPTO-50K.



Dataset source:



https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/USPTO_50K.csv



The dataset contains chemical reaction SMILES and reaction-class labels.



**Dataset processing summary:**



| Description | Records |

|---|---:|

| Original dataset | 50, 016 |

| Records after cleaning and validation | 49, 957 |

| Invalid records | 0 |

| Sample selected for main experiments | 1, 000 |

| Sample used for atom mapping and template analysis | 100 |



A stratified sample of 1, 000 reactions was selected to preserve the distribution of reaction classes.



### Sonogashira Condition Dataset



A separate file, `data/sonogashira_conditions.csv`, contains 12 illustrative reaction-condition records.



It includes:

- Catalyst

- Base

- Solvent

- Temperature

- Yield percentage



These records are demonstration data used to illustrate Gaussian Process modelling and candidate ranking. They are not presented as experimentally verified reaction measurements.



---



## 5. Project Methodology



### Module 1: Data Preprocessing



File: `src/preprocessing.py`



The raw USPTO-50K dataset is processed to prepare valid reaction records.



**Operations:**

- Load the reaction dataset.

- Clean reaction SMILES.

- Validate reaction structures using RDKit.

- Remove exact duplicate records.

- Retain valid reactions.

- Generate a stratified sample of 1, 000 reactions.

- Save cleaned and processed datasets.



**Generated files:**

- `USPTO_50K_cleaned.csv`

- `USPTO_1000_sample.csv`

- `preprocessing_summary.csv`



### Module 2: Molecular Fingerprints and Reaction Clustering



File: `src/reaction_analysis.py`



RDKit Morgan fingerprints are generated to represent molecular structures.



**Methodology:**

1. Generate 2, 048-bit Morgan fingerprints for reactants.

2. Generate 2, 048-bit Morgan fingerprints for products.

3. Concatenate the fingerprints into 4, 096-dimensional reaction representations.

4. Apply K-Means clustering.

5. Use PCA to obtain two-dimensional coordinates for visualization.

6. Analyse cluster distributions and reaction classes.



**Clustering configuration:**

- Input reactions: 1, 000

- Fingerprint dimensions: 4, 096

- Number of clusters: 8



**Silhouette score:** -0.0083



The low silhouette score indicates weak cluster separation. The clustering is exploratory and does not demonstrate that each cluster represents a distinct chemical reaction mechanism.



**Generated files:**

- `reaction_fingerprints.npz`

- `USPTO_reaction_clusters.csv`

- `cluster_summary.csv`

- `class_cluster_distribution.csv`

- `reaction_pca_coordinates.csv`

- `reaction_analysis_summary.csv`



### Module 3: Reaction Atom Mapping



File: `src/atom_mapping.py`



RXNMapper is used to generate atom-mapped reaction SMILES.



Atom mapping helps establish correspondence between atoms in reactants and products.



**Results:**



| Metric | Result |

|---|---:|

| Reactions processed | 100 |

| Successfully mapped | 100 |

| Failed mappings | 0 |

| Average mapping confidence | 0.7218 |



Mapping confidence is a model output and should not be interpreted as the probability that the reaction or its mechanism is chemically correct.



**Generated files:**

- `USPTO_atom_mapped.csv`

- `atom_mapping_summary.csv`



### Module 4: Reaction-Centre and Template Extraction



File: `src/reaction_templates.py`



Mapped reactions are analysed to identify bond changes between reactants and products.



The workflow:

- Compare mapped bonds.

- Detect bond formation and bond-order changes.

- Identify local reaction-centre atoms.

- Generate simplified local reaction-centre SMARTS.

- Analyse template frequencies.



**Results:**



| Metric | Result |

|---|---:|

| Reactions analysed | 100 |

| Reactions with detected bond changes | 75 |

| Extracted local templates | 75 |

| Unique template signatures | 63 |

| Template extraction errors | 0 |



The extracted templates are simplified radius-one reaction-centre representations. They are not full generalized or chemically validated reaction templates.



**Generated files:**

- `reaction_templates.csv`

- `reaction_bond_changes.csv`

- `template_frequency.csv`

- `template_extraction_errors.csv`

- `template_extraction_summary.csv`



### Module 5: Reaction Classification Using Machine Learning



File: `src/reaction_prediction.py`



Three machine-learning models are trained to classify reaction classes using concatenated reactant and product fingerprints.



**Models:**

- Logistic Regression

- Random Forest

- Linear Support Vector Machine



**Experimental configuration:**

- Total samples: 1, 000

- Training samples: 800

- Testing samples: 200

- Train-test split: 80:20

- Stratification: Enabled

- Random state: 42



**Results:**



| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |

|---|---:|---:|---:|---:|

| Logistic Regression | 61.00% | 51.74% | 47.30% | 48.69% |

| Random Forest | 69.50% | 51.33% | 40.17% | 42.64% |

| Linear SVM | 63.50% | 52.64% | 52.80% | 52.30% |



**Observations:**

- Random Forest achieved the highest accuracy.

- Linear SVM achieved the highest macro F1-score.

- Macro metrics help assess performance across classes rather than allowing frequent classes to dominate the evaluation.



This experiment uses both reactant and product information, so it is a retrospective reaction-classification experiment.



### Module 6: Reactant-Only Reaction Classification



File: `src/reactant_only_prediction.py`



A separate experiment uses only reactant molecular fingerprints to classify reaction classes.



This provides a more realistic prospective input setting because product fingerprints are not supplied to the model.



**Methodology:**

1. Extract reactant SMILES.

2. Generate 2, 048-bit Morgan fingerprints.

3. Split the data into training and testing sets.

4. Train three classification models.

5. Evaluate the predictions using classification metrics.



**Results:**



| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |

|---|---:|---:|---:|---:|

| Logistic Regression | 56.00% | 43.81% | 41.24% | 41.94% |

| Random Forest | 60.00% | 52.84% | 44.41% | 46.21% |

| Linear SVM | 52.00% | 41.07% | 41.06% | 40.99% |



**Observation:**



Random Forest achieved the highest accuracy and macro F1-score in the reactant-only experiment.



This experiment predicts reaction classes, not product structures or reaction yields.



### Module 7: Unified Model Comparison



File: `src/compare_prediction_experiments.py`



The results from both classification experiments are combined to compare model performance.



**Key observations:**

- Random Forest achieved the highest accuracy in both experiments.

- Linear SVM achieved the highest macro F1-score in the reactant-plus-product experiment.

- Random Forest achieved the highest macro F1-score in the reactant-only experiment.

- Classification performance varies according to the molecular information provided to the models.



The experiments have different input information and should not be treated as a direct like-for-like comparison of prospective prediction performance.



**Generated files:**

- `prediction_experiment_comparison.csv`

- `prediction_experiment_summary.txt`

- `comparison_accuracy.png`

- `comparison_macro_precision.png`

- `comparison_macro_recall.png`

- `comparison_macro_f1.png`



### Module 8: Sonogashira Bayesian Optimization Demonstration



File: `src/sonogashira_bayesian_optimization.py`



This module demonstrates the use of Gaussian Process regression and Expected Improvement for reaction-condition ranking.



**Workflow:**



1. Load the illustrative Sonogashira condition dataset.

2. Encode categorical variables such as catalyst, base and solvent.

3. Scale numerical features.

4. Train a Gaussian Process regression model.

5. Generate candidate reaction conditions.

6. Predict candidate yields and uncertainty.

7. Calculate Expected Improvement.

8. Rank candidate conditions.



**Model components:**

- Gaussian Process Regression

- MatÃ©rn kernel

- White Noise kernel

- Expected Improvement acquisition function



**Results:**



| Parameter | Result |

|---|---:|

| Training records | 12 |

| Candidate conditions generated | 270 |

| Modelling method | Gaussian Process |

| Ranking method | Expected Improvement |



**Top-ranked model-generated candidate:**



| Parameter | Predicted result |

|---|---|

| Catalyst | Pd(OAc)2 |

| Base | Et3N |

| Solvent | DMF |

| Temperature | 120Â°C |

| Predicted yield | Approximately 62.81% |



The predicted yield is a model estimate based on the illustrative input records. It is not an experimentally measured yield or a validated laboratory recommendation.



**Generated files:**

- `sonogashira_bayesian_candidates.csv`

- `sonogashira_optimization_summary.csv`

- `sonogashira_bayesian_ranking.png`

- `sonogashira_prediction_uncertainty.png`



---



## 6. Overall Project Results



| Component | Main Result |

|---|---|

| USPTO-50K preprocessing | 49, 957 valid records |

| Main reaction analysis | 1, 000 reactions |

| Reaction fingerprints | 4, 096 dimensions |

| Reaction clustering | 8 clusters |

| Atom mapping | 100 successful mappings |

| Bond-change analysis | 75 reactions with detected changes |

| Local template extraction | 75 templates |

| Reactant-only classification | Best accuracy: 60% |

| Reactants-plus-products classification | Best accuracy: 69.5% |

| Bayesian optimization demonstration | 270 candidate conditions ranked |



---



## 7. Visualizations



All generated figures are stored in the `results/` folder.



### Reaction Analysis



![Reaction Clustering](results/reaction_clusters.png)



![Reaction Class Distribution](results/reaction_class_distribution.png)



![Cluster Distribution](results/cluster_distribution.png)



### Reaction Template Analysis



![Top Reaction Templates](results/top_reaction_templates.png)



![Bond Change Distribution](results/bond_change_distribution.png)



![Template Extraction Status](results/template_extraction_status.png)



### Machine Learning Model Comparison



![Reaction Model Comparison](results/reaction_model_comparison.png)



![Reactant Only Model Comparison](results/reactant_only_model_comparison.png)



![Prediction Accuracy Comparison](results/comparison_accuracy.png)



![Macro F1 Comparison](results/comparison_macro_f1.png)



### Sonogashira Bayesian Optimization



![Bayesian Candidate Ranking](results/sonogashira_bayesian_ranking.png)



![Prediction Uncertainty](results/sonogashira_prediction_uncertainty.png)



---



## 8. Project Structure



```text

reaction_informatics_simple/

â”‚

â”œâ”€â”€ data/

â”‚   â”œâ”€â”€ raw/

â”‚   â”‚   â””â”€â”€ USPTO_50K.csv

â”‚   â”‚

â”‚   â”œâ”€â”€ processed/

â”‚   â”‚   â”œâ”€â”€ USPTO_50K_cleaned.csv

â”‚   â”‚   â”œâ”€â”€ USPTO_1000_sample.csv

â”‚   â”‚   â”œâ”€â”€ USPTO_atom_mapped.csv

â”‚   â”‚   â”œâ”€â”€ reaction_fingerprints.npz

â”‚   â”‚   â”œâ”€â”€ reaction_templates.csv

â”‚   â”‚   â”œâ”€â”€ reaction_predictions.csv

â”‚   â”‚   â”œâ”€â”€ reactant_only_predictions.csv

â”‚   â”‚   â”œâ”€â”€ prediction_experiment_comparison.csv

â”‚   â”‚   â””â”€â”€ sonogashira_bayesian_candidates.csv

â”‚   â”‚

â”‚   â”œâ”€â”€ sample_reactions.csv

â”‚   â””â”€â”€ sonogashira_conditions.csv

â”‚

â”œâ”€â”€ src/

â”‚   â”œâ”€â”€ preprocessing.py

â”‚   â”œâ”€â”€ reaction_analysis.py

â”‚   â”œâ”€â”€ atom_mapping.py

â”‚   â”œâ”€â”€ reaction_templates.py

â”‚   â”œâ”€â”€ template_visualization.py

â”‚   â”œâ”€â”€ reaction_prediction.py

â”‚   â”œâ”€â”€ reactant_only_prediction.py

â”‚   â”œâ”€â”€ compare_prediction_experiments.py

â”‚   â””â”€â”€ sonogashira_bayesian_optimization.py

â”‚

â”œâ”€â”€ results/

â”‚   â”œâ”€â”€ reaction_clusters.png

â”‚   â”œâ”€â”€ reaction_class_distribution.png

â”‚   â”œâ”€â”€ top_reaction_templates.png

â”‚   â”œâ”€â”€ reaction_model_comparison.png

â”‚   â”œâ”€â”€ reactant_only_model_comparison.png

â”‚   â”œâ”€â”€ comparison_accuracy.png

â”‚   â”œâ”€â”€ sonogashira_bayesian_ranking.png

â”‚   â””â”€â”€ sonogashira_prediction_uncertainty.png

â”‚

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ README.md

â””â”€â”€ .gitignore

```



The processed data and results folders contain additional CSV, NPZ, TXT and PNG files beyond the representative files shown above.



---



## 9. Installation and Setup



### Prerequisites



- Python 3.11 recommended

- pip

- Git

- Windows, Linux or macOS



### Step 1: Clone the Repository



```bash

git clone YOUR_GITHUB_REPOSITORY_URL

cd reaction_informatics_simple

```



### Step 2: Create a Virtual Environment



**Windows PowerShell:**



```powershell

python -m venv .venv

.venv\Scripts\Activate.ps1

```



### Step 3: Install Dependencies



```bash

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

```



RDKit installation can vary by operating system. If pip installation fails, use Conda:



```bash

conda create -n reaction-info python=3.11

conda activate reaction-info

conda install -c conda-forge rdkit

pip install pandas numpy scikit-learn matplotlib scipy rxnmapper

```



---



## 10. Running the Project



Run the following commands from the main project directory.



```bash

python src/preprocessing.py

```



```bash

python src/reaction_analysis.py

```



```bash

python src/atom_mapping.py

```



```bash

python src/reaction_templates.py

```



```bash

python src/template_visualization.py

```



```bash

python src/reaction_prediction.py

```



```bash

python src/reactant_only_prediction.py

```



```bash

python src/compare_prediction_experiments.py

```



```bash

python src/sonogashira_bayesian_optimization.py

```



**Important:** The preprocessing script expects the raw USPTO-50K CSV in `data/raw/USPTO_50K.csv`. The Sonogashira module expects `data/sonogashira_conditions.csv`.



Some modules depend on outputs generated by earlier modules, so run them in the order shown.



---



## 11. Limitations



This project is an educational and exploratory implementation.



1. The main reaction analysis uses a stratified sample of 1, 000 reactions rather than the entire cleaned dataset.

2. Atom mapping and template extraction are performed on only 100 reactions.

3. The classification experiments use a single train-test split. Cross-validation and external validation have not been performed.

4. The USPTO-50K reaction classes are imbalanced, and rare classes have very few test samples.

5. Reactant-plus-product classification is retrospective because it uses product information.

6. Reactant-only classification predicts reaction classes, not product structures or reaction yields.

7. The K-Means clustering result has a low silhouette score, indicating weak separation.

8. The extracted SMARTS representations are simplified local reaction-centre templates and have not been chemically validated.

9. The Sonogashira condition dataset contains only 12 illustrative records.

10. Bayesian optimization rankings are model-generated and have not been validated experimentally.

11. No new laboratory experiments or measured reaction yields were generated.



---



## 12. Future Improvements



- Expand reaction analysis to a larger dataset.

- Implement repeated cross-validation and external model evaluation.

- Improve reaction-centre detection and generalized reaction-template extraction.

- Explore more advanced reaction classification and prediction architectures.

- Investigate graph neural networks for molecular representations.

- Use experimentally verified reaction-condition and yield datasets.

- Implement iterative Bayesian optimization using real experimental feedback.

- Improve model uncertainty estimation and chemical interpretability.



---



## 13. References and Acknowledgements



**USPTO-50K Dataset**



DeepChem dataset repository:



https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/USPTO_50K.csv



**RDKit**



https://www.rdkit.org/



**RXNMapper**



https://github.com/rxn4chemistry/rxnmapper



**Scikit-learn**



https://scikit-learn.org/



---



## 14. Conclusion



This project demonstrates an end-to-end exploratory workflow for reaction informatics, combining chemical data preprocessing, molecular fingerprinting, reaction clustering, atom mapping, reaction-centre analysis, machine-learning classification and Bayesian optimization.



It provides practical experience in applying Python-based cheminformatics and machine-learning techniques to chemical reaction data while highlighting the importance of dataset quality, experimental validation, class imbalance and model limitations.



**Project Domain:** Cheminformatics | Reaction Informatics | Computational Chemistry | Machine Learning | Bayesian Optimization



**Purpose:** Academic learning, research exploration and technical portfolio development.





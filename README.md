# Chemprop-RF: A Hybrid Approach to Chemical Property Prediction

This repo contains the code for Chemprop-RF, a hybrid machine learning method for chemical property prediction that combines the Directed Message Passing Neural Network (d-MPNN) component of Chemprop with a Random Forest classifier or regressor.

The core idea is to leverage the d-MPNN's ability to learn molecular embeddings (learned fingerprints) optimized for a specific prediction task and then use a traditionally high-performing model on tabular data, such as a Random Forest, for the final prediction step, replacing the standard Feed-Forward Neural Network (FFN) in Chemprop.

The results, following a statistically robust comparison protocol, suggest that this hybrid approach can outperform both a standard Chemprop model and a Random Forest model trained on Morgan fingerprints, particularly in low-data regimes.

## Local development

### Prerequisites

- [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/download.html)

### Create Environment

The following commands will setup an environment where you can run and test the application locally:

```bash
git clone git@github.com:jonswain/git@github.com:jonswain/chemprop-rf.git
cd chemprop-rf
conda env create -f environment.ml
conda activate chemprop-rf
code .
```

## Results

The comparison uses $5 \times 5$ cross-validation (5 different random seeds, each with 5 folds) as recommended by [Practically Significant Method Comparison Protocols for Machine Learning in Small Molecule Drug Discovery](https://doi.org/10.1021/acs.jcim.5c01609). 

Two datasets were used:

- Classification: Bile Salt Export Pump (BSEP) dataset (smaller dataset).

- Regression: Polaris LogS dataset (larger dataset).

### Classification (BSEP) 

For the BSEP classification task, statistical analysis (ANOVA followed by Tukey's HSD post-hoc test) of the Matthews Correlation Coefficients (MCCs) revealed a statistically significant difference in performance between all three models. The Chemprop-RF model performed the best for the classification task.

### Regression (LogS)

Performance was measured using the Coefficient of Determination ($R^2$) for the LogS regression task. The Random Forest (Morgan) model performed statistically significantly worse than the other two, but there was no statistically significant difference between the performance of Chemprop and Chemprop-RF.

### Conclusion

The BSEP classification dataset is significantly smaller (807 entries) than the LogS regression dataset (2,173 entries). The superior performance of Chemprop-RF on the smaller dataset suggests that this hybrid approach may be particularly effective for low-data problems, where there may not be enough data to fully train and optimize the parameters of the Chemprop Feed-Forward Neural Network (FFN) for the final prediction layer.
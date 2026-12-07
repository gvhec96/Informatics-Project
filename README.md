# Examining and Predicting Substance Use Risk Through Its Contributing Factors

A machine learning study on **NSDUH survey data (2015–2020)**. It identifies which demographic, socioeconomic and mental-health factors are associated with substance use, **classifies** whether a respondent used alcohol or other drugs in the past year, and **predicts how often** they used them.

> INFO-I501 · Group 3 · Fall 2022 · Indiana University–Purdue University Indianapolis (IUPUI)

**Headline results**

| Task | Best model | Result |
|---|---|---|
| Alcohol use (yes/no) | CatBoost Classifier | ROC-AUC **0.836**, test accuracy 75.4% |
| Other drug use (yes/no) | CatBoost Classifier | ROC-AUC **0.834**, test accuracy 73.9% |
| Alcohol frequency (per year) | Random Forest Regressor | RMSE 86.6, R² 0.094 |
| Other drug frequency (per year) | Random Forest Regressor | RMSE 143.6, R² 0.089 |

Predicting *whether* someone uses a substance works reasonably well from these factors. Predicting *how often* is much harder: the regression models explain less than 10% of the variance (see [Limitations](#limitations)).

---

## Table of Contents

- [Aim and Purpose](#aim-and-purpose)
- [Background](#background)
- [Hypothesis](#hypothesis)
- [Data](#data)
- [Methodology](#methodology)
- [Exploratory Analysis and Statistical Tests](#exploratory-analysis-and-statistical-tests)
- [Models](#models)
- [Results](#results)
- [Limitations](#limitations)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Team](#team)
- [References](#references)
- [License](#license)

---

## Aim and Purpose

**Aim.** Determine which factors contribute to substance use and predict the frequency of that use.

**Purpose.** Identify the factors that influence both the *risk* of substance use and its *frequency*, in order to separate risk factors from protective factors, and so contribute to the creation of evidence-based prevention programs.

## Background

- The UN and WHO recommend treating substance use as a public health issue and using data to drive policy decisions.
- **Risk factors** increase the probability of an event occurring; **protective factors** reduce it.
- NSDUH has been used in many studies of drug abuse risk factors, including studies of sexual minorities (2021 data), Alcohol Use Disorder (2002–2019 data), and medical versus recreational cannabis use (2013 data).

## Hypothesis

- **H₀:** the examined factors do not have a relation to substance use in the past year.
- **H₁:** the examined factors have a relation to substance use in the past year.

Examined factors: ethnicity, gender, income, government assistance, age, education, depression, population density.

## Data

| | |
|---|---|
| **Source** | National Survey on Drug Use and Health (NSDUH), public use files, SAMHSA |
| **Years** | 2015–2020 (six annual datasets merged into one master dataset) |
| **Size** | 315,661 rows × 48 columns after merging and feature creation |
| **Download** | https://www.samhsa.gov/data/data-we-collect/nsduh-national-survey-drug-use-and-health/datafiles |

Raw data is **not included** in this repository. The original notebook pulled each year's file directly from SAMHSA with `pd.read_table`, selecting only the variables used in the analysis.

### Variables

**Independent variables** (all treated as categorical):

| Group | Variables |
|---|---|
| Demographics | `NEWRACE2` race/ethnicity, `CATAGE` age category, `IRSEX` gender |
| Education & work | `IREDUHIGHST2` education, `IRWRKSTAT` employment |
| Economic | `IRPINC3` annual household income, `INCOME` total family income, `IRFAMSOC` government assistance, `IRPRVHLT` health insurance |
| Geography | `PDEN10` population density, `COUTYP4` county metro status |
| Mental health | `AMDEYR` past-year major depression, `AMHTXND2` perceived unmet need for mental health treatment, `ASDSHOM2` / `ASDSWRK2` / `ASDSREL2` / `ASDSSOC2` / `ASDSOVL2` depression role-impairment measures |

**Target variables:**

| Variable | Meaning | Used for |
|---|---|---|
| `ALCCAT` | 1 if alcohol use frequency (`IRALCFY`) is non-zero, else 0 | Classification |
| `ALLDGSCAT` | 1 if the combined other-drug frequency (`ALLDGS`) is non-zero, else 0 | Classification |
| `IRALCFY` | Alcohol use frequency per year | Regression |
| `ALLDGS` | Combined yearly frequency of marijuana, crack, cocaine, methamphetamine, heroin, hallucinogens and inhalants | Regression |

Because most respondents did not use drugs other than alcohol and marijuana, the other substances were combined into `ALLDGS`.

## Methodology

```mermaid
flowchart LR
    A[NSDUH 2015-2020<br/>merged dataset] --> B[Cleaning: missing values,<br/>recoding, EDA]
    B --> C[Statistical tests:<br/>Kruskal-Wallis, Chi-square]
    C --> D[One-hot encoding]
    D --> E[SMOTE class balancing]
    E --> F[80/20 train-test split]
    F --> G[Classification:<br/>ALCCAT, ALLDGSCAT]
    D --> H[Drop non-users]
    H --> I[Regression:<br/>IRALCFY, ALLDGS]
    G --> J[Evaluation and<br/>feature importance]
    I --> J
```

1. **Data collection:** merged the six 2015–2020 NSDUH datasets.
2. **Cleaning:** nulls in `AMHTXND2` and `AMDEYR` were imputed with the mode (0 = No); numeric survey codes were recoded to their category names.
3. **Encoding:** one-hot (dummy) encoding of all categorical predictors.
4. **Classification setup:** SMOTE was used to balance the classes (alcohol users were 61% of the data before SMOTE, 50/50 after), followed by an 80% / 20% train-test split.
5. **Regression setup:** respondents with zero use were removed (that distinction is handled by the classifiers), then split into train and test sets.
6. **Hyperparameter tuning:** Random Forest models used Randomized Search; CatBoost classifiers used Bayesian Search with stratified k-fold cross-validation.

## Exploratory Analysis and Statistical Tests

Both frequency variables failed the normality test (`scipy.stats.normaltest`) and are positively skewed, so a non-parametric test was used.

**Kruskal-Wallis (difference in group medians)**

| Factor | Alcohol (p) | Other drugs (p) | Significant at 0.05? |
|---|---|---|---|
| Race | 0.006 | 0.004 | Yes |
| Age | 0.02 | 0.02 | Yes |
| Education | 0.0005 | 0.0007 | Yes |
| Gender | 0.12 | 0.12 | No |

**Chi-square (independence from past-year use)**

| Factor | Alcohol | Other drugs |
|---|---|---|
| Race | Dependent (p ≈ 0) | Dependent (p ≈ 0) |
| Education | Dependent (p ≈ 0) | Dependent (p ≈ 0) |
| Gender | Not significant (p = 0.125) | Dependent (p very small) |

**Descriptive findings**

- **Alcohol frequency** was highest among White respondents, ages 26–34, people with household income of $75,000 or more, and college graduates. It was lowest among Asian respondents, ages 12–17, income under $20,000, and the lowest education levels.
- **Other-drug frequency** was highest among Native American/Alaska Native respondents, ages 18–25, income under $20,000, and people with some college but no degree. It was lowest among Asian respondents, ages 12–17, and income of $75,000 or more.
- The share of respondents with non-zero alcohol use ranges from 22% (ages 12–17) to 79% (ages 26–34).

**Conclusion:** the null hypothesis is rejected. The examined factors are related to past-year substance use, though gender was not significant for alcohol.

## Models

| Task | Models |
|---|---|
| Classification | Logistic Regression, Random Forest Classifier, CatBoost Classifier |
| Regression | Linear Regression, Random Forest Regressor, CatBoost Regressor |

Random Forest classifier best parameters (Randomized Search; the deck reports the same values for both targets): `n_estimators=71`, `min_samples_split=22`, `min_samples_leaf=4`, `max_features='sqrt'`, `max_depth=26`, `bootstrap=False`.

## Results

### Classification

Sensitivity is the recall of the "user" class and specificity is the recall of the "non-user" class. Models were selected by ROC-AUC.

**Alcohol use (`ALCCAT`)**

| Model | Train acc. | Test acc. | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7527 | 0.7558 | 0.8138 | 0.6883 | 0.8286 |
| Random Forest | 0.7746 | 0.7465 | 0.7920 | 0.7005 | 0.8240 |
| **CatBoost** | 0.7699 | 0.7537 | 0.7353 | 0.7722 | **0.8357** |

**Other-drug use (`ALLDGSCAT`)**

| Model | Train acc. | Test acc. | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7256 | 0.7255 | 0.6863 | 0.7649 | 0.8120 |
| Random Forest | 0.7470 | 0.7234 | 0.7567 | 0.6899 | 0.8021 |
| **CatBoost** | 0.7471 | 0.7388 | 0.6360 | 0.8420 | **0.8341** |

The three models were close; CatBoost had the highest AUC for both targets.

### Regression

**Alcohol frequency (`IRALCFY`)**

| Metric | Linear Regression | Random Forest | CatBoost |
|---|---|---|---|
| MAE | 67.33 | 66.65 | 67.07 |
| MSE | 7,585.80 | 7,501.85 | 7,524.60 |
| RMSE | 87.10 | **86.61** | 86.74 |
| R² | 0.0773 | **0.0937** | 0.0885 |
| MAPE | 6.05 | **5.85** | 5.96 |

**Other-drug frequency (`ALLDGS`)**

| Metric | Linear Regression | Random Forest | CatBoost |
|---|---|---|---|
| MAE | 116.80 | 117.22 | 118.37 |
| MSE | 20,683.89 | 20,632.54 | 20,989.04 |
| RMSE | 143.82 | **143.64** | 144.88 |
| R² | 0.0865 | 0.0888 | **0.0936** |
| MAPE | 15.83 | 16.08 | 16.58 |

Random Forest was selected for both targets because it had the lowest RMSE. Linear Regression produced negative predictions, which are impossible for a frequency; the Random Forest and CatBoost regressors did not.

### Feature importance

- **Most predictive of use (classification):** race, age, employment, annual household income and education (plus total family income for other drugs).
- **Most predictive of frequency (regression):** gender, race, age, education, employment and annual household income (plus total family income for other drugs).
- **Least predictive (all models):** the depression role-impairment measures (`ASDSOVL2`, `ASDSSOC2`, `ASDSREL2`, `ASDSHOM2`), along with a few rare categories such as "Native Hawaiian" race and "Fifth grade or less" education.

## Limitations

- **Weak frequency models.** R² is about 0.08–0.09 for every regression model, so frequency is only weakly explained by these factors.
- **Skewed, zero-heavy targets.** Most respondents used no substance other than alcohol, and frequencies are positively skewed. A Box-Cox transform was tried but changed the target's scale; hurdle and zero-inflated models were considered but not implemented.
- **Categorical predictors.** Nearly all predictors are categorical, which caused scaling issues with the quantitative targets.
- **Possible optimistic test scores.** SMOTE was applied before the train-test split, so synthetic samples can appear in both sets. A stricter setup would split first and oversample only the training data.
- **Survey design.** NSDUH is self-reported, cross-sectional and weighted; the models show associations, not causes, and survey weights were not used in modeling.
- **Comparability across years.** SAMHSA documents survey redesigns (2015, and the 2020–2021 data-collection changes) that limit pooling some variables across years.
- **Not a diagnostic tool.** For research and prevention planning only, not for decisions about individuals.

## Repository Structure

> [fill in: adjust to match the actual repository]

```
.
├── notebooks/    # analysis notebook(s)
├── reports/      # project presentation
├── requirements.txt
└── README.md
```

## Getting Started

**Libraries used:** pandas, numpy, scipy, scikit-learn, imbalanced-learn (SMOTE), catboost, scikit-optimize (Bayesian search), scikit-plot, matplotlib.

```bash
git clone https://github.com/gvhec96/[fill-in-repo-name].git
cd [fill-in-repo-name]
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy scipy scikit-learn imbalanced-learn catboost scikit-optimize scikit-plot matplotlib
```

Then open the notebook in `notebooks/` and run it top to bottom. It downloads the NSDUH files from SAMHSA (see [Data](#data)), so it needs an internet connection.

## Team

- Jose Cordova
- Vishal Harihar Ganapathy Krishnan ([GitHub](https://github.com/gvhec96) · [LinkedIn](https://linkedin.com/in/vishal-harihar/))
- Shikhar Shukla
- Shravani Basanthpur
- Pravalika Reddy Arakoti
- Pallavi Singh
- Anantha Sai Varma Pericherla

Indiana University–Purdue University Indianapolis, Indianapolis, Indiana, USA

## References

- Center for Behavioral Health Statistics and Quality. (2021). *2020 National Survey on Drug Use and Health Public Use File Codebook*. Substance Abuse and Mental Health Services Administration, Rockville, MD.
- Centers for Disease Control and Prevention. (2022). *High Risk Substance Use in Youth*.
- NIDA. (2020, May 25). *What are risk factors and protective factors?*
- Rosner, B., Neicun, J., Yang, J. C., & Roman-Urrestarazu, A. (2021). Substance use among sexual minorities in the US: linked to inequalities and unmet need for mental health treatment? Results from the National Survey on Drug Use and Health (NSDUH). *Journal of Psychiatric Research, 135*, 107–118. https://doi.org/10.1016/j.jpsychires.2020.12.023
- Lin, L. A., Ilgen, M. A., Jannausch, M., & Bohnert, K. M. (2016). Comparing adults who use cannabis medically with those who use recreationally: Results from a national sample. *Addictive Behaviors, 61*, 99–103. https://doi.org/10.1016/j.addbeh.2016.05.015
- Waddell, J. T. (2021). Between- and within-group effects of alcohol and cannabis co-use on AUD/CUD in the NSDUH 2002–2019. *Drug and Alcohol Dependence, 225*, 108768. https://doi.org/10.1016/j.drugalcdep.2021.108768
- Volkow, N. D., Poznyak, V., Saxena, S., & Gerra, G. (2017). Drug use disorders: impact of a public health rather than a criminal justice approach. *World Psychiatry, 16*(2), 213–214. https://doi.org/10.1002/wps.20428
- Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research, 16*.

## License

[fill in: e.g. MIT]. The NSDUH data is published by SAMHSA and is subject to its terms of use.

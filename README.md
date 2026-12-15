# Algorithmic Fairness: Mitigating Gender Bias on the ACSIncome Dataset

Project work for the Second-Level Master's in Machine Learning and Big Data, Università di Padova (2023).

The project measures gender bias in income-prediction models and compares techniques to reduce it. Bias is measured as the gap between men and women in the models' error rates.

## Project structure

* `fairness_project.py`: the experimental pipeline.
    * **Data ingestion**: loading and parsing the dataset in ARFF format.
    * **Exploratory analysis**: distributions of the sensitive attributes (sex, race, place of birth) and of income.
    * **Baseline and debiasing**: training and evaluation of the models under each technique.
    * **Bias measurement**: per-gender metrics and comparison plots.
* `Project_work_slides_Gianluca_Ercolani.pdf`: presentation slides (in Italian) with the framework, the dataset choice and the results.
* `requirements.txt`: Python dependencies.

## Dataset

The experiments use **ACSIncome**, built from the 2018 American Community Survey (ACS) Public Use Microdata Sample, with about 1.66 million observations. It is a modern alternative to the classic UCI Adult dataset (48,842 observations, 1994 data).

Sensitive attributes analyzed:

* `SEX`
* `RAC1P` (race)
* `POBP` (place of birth)

The dataset file is not included in this repository. Set `arff_file_path` in the script to your local copy before running it.

## Method

**Baseline**: a multi-layer perceptron (`MLPClassifier`, scikit-learn) trained on all features.

**Data-based debiasing techniques**, applied to the baseline:

* Debiasing by unawareness: the gender attribute is removed from the features.
* Equalizing the number of datapoints per gender.
* Augmenting the data with counterfactuals.

**Model-based comparison**: Logistic Regression, Random Forest, Gaussian Naive Bayes, MLP and SVC are trained on the same data and compared over several training sessions.

**Metrics**, computed separately for men and women: accuracy, positive rate, negative rate, true positive rate and true negative rate.

## Results

* Debiasing by unawareness reduced the gender gap in 4 of the 5 metrics. The literature notes that this technique falls short when other features correlate with the protected attribute.
* Equalizing the number of datapoints reduced the gap in all the metrics, without closing it completely.
* The model-based comparison showed notable differences in bias between models.

## How to run

```bash
pip install -r requirements.txt
python fairness_project.py
```

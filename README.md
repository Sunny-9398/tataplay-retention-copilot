# Tata Play Capstone Project

## Overview

This project develops an end-to-end data analytics and AI-powered customer retention solution for Tata Play.

The project covers data cleaning, SQL analysis, churn prediction, customer segmentation, recharge prediction, revenue-at-risk prioritization, ticket classification, policy-based Retrieval-Augmented Generation (RAG), and an LLM-powered Retention Copilot.


## System Architecture

```mermaid
flowchart TD
    A["Raw Subscriber, Recharge and Ticket Data"]
    B["Data Cleaning and Validation"]
    C[("SQLite Database")]
    D["SQL Analytics"]
    E["Feature Engineering"]
    F["Random Forest Churn Prediction"]
    G["KMeans Customer Segmentation"]
    H["Ridge / Lasso Spend Prediction"]
    I["Revenue-at-Risk Prioritization"]
    J["Ticket Classification and Extraction"]
    K["Policy Documents"]
    L["RAG Assistant - Embeddings + ChromaDB"]
    M["Retention Copilot"]
    N["Validated Retention Briefs"]

    A --> B
    B --> C
    C --> D
    C --> E
    E --> F
    E --> G
    E --> H
    F --> I
    H --> I
    A --> J
    K --> L
    F --> M
    G --> M
    I --> M
    L --> M
    M --> N
```


### Project Objectives

- Prepare and validate subscriber and recharge datasets.
- Identify subscribers at risk of churn using machine learning.
- Segment customers based on tenure, viewing behaviour and recharge patterns.
- Predict next-cycle recharge amounts.
- Prioritize subscribers based on potential revenue at risk.
- Classify and extract information from customer support tickets.
- Retrieve relevant policy information using semantic search.
- Generate personalized retention recommendations using an LLM.

## Reproduce

### Prerequisites

- Python 3.x
- Virtual environment
- pandas, NumPy and scikit-learn
- SQLite
- ChromaDB and sentence-transformers
- LangChain
- Pydantic
- joblib and requests

### Project Structure

```text
capstone project/
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── policies/
│   └── tataplay.db
│
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── retention_priority.csv
│   ├── retention_briefs.jsonl
│   └── other evaluation outputs
│
├── src/
│   ├── features.py
│   ├── build_churn_data.py
│   ├── segment_subscribers.py
│   ├── spend_model.py
│   ├── rag_assistant.py
│   ├── llm_client.py
│   └── copilot.py
│
├── mock_llm.py
└── README.md
```

### Execution

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Execute the main modelling scripts in sequence:

```powershell
python src\build_churn_data.py
python src\segment_subscribers.py
python src\spend_model.py
```

Execute the ticket processing and RAG evaluation scripts as configured in the project.

Generate retention briefs:

```powershell
python src\copilot.py
```

The default LLM configuration uses the deterministic mock implementation. Live LLM access requires the appropriate API configuration.

---

# Part A – Data Preparation and SQL Analysis

## 1. Data Cleaning

The following cleaning rules were applied to the raw datasets.

### Subscribers

| Cleaning Metric | Result |
|---|---:|
| Exact duplicate rows removed | 15 |
| City values standardized | 892 |
| Missing/unmapped city values | 0 |
| Auto-renew values standardized | 695 |
| Invalid age values converted to missing | 6 |
| Total missing age values | 104 |
| Missing payment mode values | 114 |
| Total subscribers | 2,400 |
| Churned subscribers | 514 |
| Churn percentage | 21.42% |

City distribution:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto-renew distribution:

| Auto Renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

### Recharges

| Cleaning Metric | Result |
|---|---:|
| Exact duplicate rows removed | 60 |
| Invalid subscriber references removed | 10 |
| Recharge amounts rebuilt | 364 |
| Amounts still missing | 0 |
| Total recharge records | 12,985 |
| Missing/invalid recharge dates | 0 |
| Successful recharge records | 11,442 |
| Failed recharge records | 1,422 |
| Pending recharge records | 121 |
| Total successful recharge amount | INR 6,457,573 |

Cleaning operations included duplicate removal, subscriber reference validation, amount conversion and rebuilding, status standardization, city standardization, auto-renew standardization and date parsing.

The cleaned subscribers and recharges datasets were saved successfully. The plans dataset was copied unchanged.

## 2. SQL Database

Created an SQLite database at:

`data/tataplay.db`

The database contains the cleaned subscriber and recharge tables and supports SQL-based analysis and subscriber-level lookups.

---

# Part B – Churn Prediction

## 1. Feature Engineering

Created a shared feature engineering module in `src/features.py`.

The feature-building function is reused by the churn modelling pipeline and Retention Copilot to maintain consistent feature calculations.

Features include:

- Subscriber tenure and age.
- Add-on count and monthly recharge.
- Weekly viewing behaviour.
- Support calls in the last 90 days.
- Successful and failed recharge counts over six months.
- Recency of the last successful recharge.
- Subscriber city, plan, payment mode and auto-renew status.

The churn target is `churned`.

The columns `closure_request_logged` and `next_cycle_recharge_inr` were excluded from the final churn model because they contain information unavailable at prediction time.

## 2. Baseline Models and Overfitting Analysis

The majority-class baseline achieved 78.5% validation accuracy but a churn F1 score of 0.000 because it predicted every subscriber as a non-churner.

Logistic Regression achieved:

- Validation accuracy: 83.3%
- Churn F1: 0.560

The unrestricted Decision Tree and Random Forest achieved 100% training accuracy, but their lower validation F1 scores indicated overfitting.

A Decision Tree depth experiment showed that depth 6 achieved the best validation F1 of 0.545.

## 3. Cross-Validation and Hyperparameter Tuning

Both models were tuned using five-fold StratifiedKFold cross-validation with shuffling and random state 42.

GridSearchCV optimized churn F1 using training data only.

- **Logistic Regression:** Best C = 100, mean CV F1 = 0.507, standard deviation = 0.035.
- **Random Forest:** Best parameters were max_depth = 8, max_features = 5 and n_estimators = 100, mean CV F1 = 0.439, standard deviation = 0.061.

Logistic Regression achieved higher mean cross-validation F1, while the Random Forest was selected for the final pipeline based on the subsequent validation and business-cost evaluation.

The selected model's probability threshold was 0.30.

## 4. Model Explainability

The top five Random Forest feature importances were:

| Feature | Importance |
|---|---:|
| Support calls in last 90 days | 0.1961 |
| Recency days | 0.0906 |
| Tenure months | 0.0818 |
| Successful recharges in six months | 0.0786 |
| HD hours watched per week | 0.0668 |

Support calls were the strongest predictor.

Logistic Regression coefficients provided additional directional insights:

- Support calls: +1.075, associated with increased churn tendency.
- Tenure months: -0.511, associated with decreased churn tendency.
- Failed recharges: +0.211, associated with increased churn tendency.

These are learned associations and should not be interpreted as proof of causation.

## 5. Model Persistence and Test Predictions

The selected Random Forest pipeline was saved to:

`outputs/churn_model.joblib`

The saved artifact contains:

- Model pipeline.
- Selected probability threshold.
- Model name.

The artifact was reloaded successfully using joblib, and predictions before and after reloading were identical.

Test predictions were exported to `outputs/test_scores.csv`.

The file contains 480 unique test subscribers and the following columns:

- `subscriber_id`
- `churn_probability`
- `churned`

## 6. Data Leakage Prevention

The project followed a train-validation-test workflow:

1. Training data was used to fit preprocessing pipelines and tune model hyperparameters.
2. Validation data was used for model comparison and probability threshold selection.
3. Test data was reserved for final evaluation and generation of test scores.

No preprocessing, hyperparameter selection or threshold tuning was performed using test data or test labels.

---

# Part C – Customer Segmentation and Spend Prediction

## 1. Customer Segmentation Using K-Means

### Business Objective

Group Tata Play subscribers into meaningful customer segments based on tenure, viewing behaviour and monthly recharge amount.

### Clustering Features

| Feature | Description |
|---|---|
| tenure_months | Subscriber tenure |
| hours_watched_per_week | Average weekly viewing hours |
| monthly_recharge_inr | Monthly recharge amount |

Used all 2,400 clean subscribers.

Applied StandardScaler before clustering. The churn label was excluded from clustering and used only for post-clustering analysis.

### K-Means Model Comparison

Evaluated K values from 2 to 8.

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.22 | 0.420 |
| 3 | 2812.96 | 0.346 |
| 4 | 2193.93 | 0.340 |
| 5 | 1781.09 | 0.343 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.364 |
| 8 | 1191.42 | 0.336 |

**Final selection: K = 4**

K=2 achieved the highest silhouette score, but K=4 provided four more actionable customer profiles.

### Final Segment Profiles

| Segment ID | Subscribers | Avg. Tenure | Avg. Viewing Hours | Avg. Recharge | Churn Rate |
|---:|---:|---:|---:|---:|---:|
| 0 | 593 | 23.58 | 7.08 | ₹301.33 | 22.43% |
| 1 | 543 | 34.16 | 22.24 | ₹559.73 | 13.44% |
| 2 | 480 | 34.20 | 33.64 | ₹942.32 | 10.62% |
| 3 | 784 | 6.32 | 14.85 | ₹513.51 | 32.78% |

### Business Segment Names

**Segment 0 – Budget Light Viewers**

- 593 subscribers.
- Lower recharge and viewing activity.
- Recommended action: Affordable plans and relevant add-on packages.

**Segment 1 – Established Regular Viewers**

- 543 subscribers.
- Long-tenured subscribers with moderate viewing activity.
- Recommended action: Renewal incentives and relevant content offers.

**Segment 2 – Premium Viewers**

- 480 subscribers.
- Highest average monthly recharge of ₹942.32.
- Recommended action: Loyalty benefits, premium content and higher-value plan upgrades.

**Segment 3 – At-Risk New Subscribers**

- 784 subscribers.
- Highest churn rate of 32.78%.
- Recommended action: Onboarding support, service-quality follow-ups and targeted retention offers.

Segment IDs are arbitrary K-Means labels, not customer-value rankings.

### New Subscriber Assignment

Tested a new subscriber with:

| Feature | Value |
|---|---:|
| Tenure | 4 months |
| Weekly viewing hours | 15 |
| Monthly recharge | ₹520 |

After standardization, Euclidean distances to the four centroids were calculated.

The minimum distance was 0.1529 for Segment 3.

Both manual distance calculation and `kmeans.predict()` assigned the subscriber to Segment 3 – At-Risk New Subscribers.

Validation: PASSED.

## 2. Collinearity Analysis and Spend Prediction

### Correlation Analysis

Five feature pairs had absolute Pearson correlation greater than 0.9.

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |

The results indicate multicollinearity among viewing-related features.

### Spend Prediction Dataset

The objective was to predict `next_cycle_recharge_inr`.

Seven numerical features were used:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

Only subscribers with `churned = 0` were included in model training and evaluation.

| Dataset | Records |
|---|---:|
| Total subscribers | 2,400 |
| Non-churned subscribers | 1,886 |
| Training records | 1,508 |
| Test records | 378 |

Used an 80/20 train-test split with random state 42.

### Regression Model Comparison

| Model | Best Alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.9941 | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.1135 | 24.6488 |

Ridge regression was selected for revenue-at-risk analysis.

Lasso reduced the coefficients of tenure, weekly viewing hours and channels watched to exactly zero.

### Coefficient Stability Experiment

Compared Linear Regression and Ridge coefficient stability using five random 80% subsamples of the training dataset.

| Model | Population Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge (alpha = 30) | 0.8955 |

Ridge coefficient variation was approximately 2.17 times smaller than Linear Regression.

This demonstrates improved coefficient stability through regularization in the presence of correlated predictors.

## 3. Revenue at Risk and Retention Prioritization

### Business Objective

Identify the 15 test subscribers with the highest potential revenue at risk.

Revenue at Risk was calculated as:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

The Ridge regression pipeline with alpha = 0.01 predicted next-cycle recharge for all 480 Part B test subscribers, including actual churners.

All 480 subscribers were ranked by revenue at risk, and the top 15 were selected.

### Results

| Metric | Result |
|---|---:|
| Test subscribers evaluated | 480 |
| Priority subscribers selected | 15 |
| Total revenue at risk | ₹8,716.53 |
| Actual churners in top 15 | 12 |
| Churner proportion in top 15 | 80% |

The priority list exceeded the assignment requirement of at least nine actual churners.

Generated `outputs/retention_priority.csv` with subscriber ID, churn probability, predicted recharge, revenue at risk, segment name and historical churn outcome.

**Evaluation limitation:** The priority list uses test-set subscribers whose actual churn outcomes are already known. It demonstrates the prioritization method rather than a forward-looking evaluation of retention effectiveness.

---

# Part D – Ticket Processing, RAG and Retention Copilot

## 1. Customer Support Ticket Processing

Implemented LLM-assisted ticket classification and information extraction.

The workflow processes customer support tickets, identifies relevant intent and extracts structured subscriber information.

### Ticket Processing Results

| Metric | Result |
|---|---:|
| Total ticket records | 150 |
| Valid records | 146 |
| Manual review records | 4 |
| Refund requests | 31 |
| Records with null subscriber IDs | 75 |

Four records were flagged for manual review.

The deterministic mock classifier had limitations with ambiguous and mixed-intent messages. In particular, negation and overlapping keywords sometimes caused the fixed keyword order to override the customer's actual intent.

Chain-of-thought prompting was considered, but it does not provide meaningful reasoning improvements for a deterministic keyword-based mock implementation.

## 2. RAG Policy Assistant

### Implementation

Five TataPlay policy documents were processed and split into overlapping text chunks.

- Embedding model: `all-MiniLM-L6-v2`
- Vector database: ChromaDB
- Distance metric: Cosine distance
- Retrieval: Top three policy chunks
- Storage: In-memory vector database

The assistant retrieves policy context and uses the LLM client to generate grounded answers.

### Retrieval Evaluation

The evaluation dataset contained 16 questions, of which 12 were answerable.

| Metric | Result |
|---|---:|
| Evaluation questions | 16 |
| Answerable questions | 12 |
| Semantic top-1 accuracy | 12/12 |
| Semantic top-3 accuracy | 12/12 |
| TF-IDF keyword baseline top-1 accuracy | 10/12 |

Semantic retrieval performed better than the keyword baseline because it identifies related meanings even when the question wording differs.

### Similarity Threshold

A similarity threshold of 0.32 was selected.

- Lowest answerable similarity: approximately 0.334.
- Highest unanswerable similarity: approximately 0.304.

The international-roaming question was the closest false positive. The narrow margin requires further validation on a larger evaluation dataset.

### Chunk-Size Experiment

| Configuration | Chunks | Top-3 Fact Retrieval | Grounded Facts |
|---|---:|---:|---:|
| 400 characters / 60 overlap | 13 | 12/12 | 12/12 |
| 200 characters / 30 overlap | 25 | 11/12 | 8/12 |

Smaller chunks sometimes separated related policy conditions, reducing the context available to the assistant.

## 3. Retention Copilot

### Business Objective

Generate a structured, policy-grounded retention recommendation for each of the 15 highest-priority subscribers.

### Implementation

Created `src/copilot.py` with the `build_brief(subscriber_id)` function.

The workflow performs the following steps:

1. Reads subscriber tenure and counts failed recharges in the six-month window using SQL queries against the SQLite database.
2. Builds the subscriber feature row using the shared `build_feature_table()` function from `src/features.py`.
3. Loads the saved Random Forest model from `outputs/churn_model.joblib`.
4. Re-scores the subscriber and verifies that the probability agrees with the saved priority probability to four decimal places.
5. Assigns a risk band using the following thresholds:
   - High: probability >= 0.40
   - Medium: probability >= 0.20
   - Low: probability < 0.20
6. Retrieves the subscriber's segment from `outputs/segments.csv`.
7. Constructs the required retention policy query and retrieves the top three policy chunks.
8. Sends subscriber facts and policy context to the LLM using a system instruction beginning with `RETENTION BRIEF`.
9. Validates the returned JSON using the Pydantic `RetentionBrief` schema.
10. Checks subscriber ID, risk band, policy source and recommendation consistency.
11. Saves all validated results to `outputs/retention_briefs.jsonl`.

### Retention Business Rules

The recommendations follow these rules:

| Condition | Recommended Action |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and grace extension |
| Otherwise, High risk and tenure >= 12 months | 15% loyalty discount |
| Otherwise, High risk | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer applies |

### Retention Copilot Results

All 15 priority subscribers received valid, structured retention briefs.

| Metric | Result |
|---|---:|
| Total briefs generated | 15 |
| Valid briefs | 15 |
| High-risk subscribers | 14 |
| Medium-risk subscribers | 1 |
| Low-risk subscribers | 0 |
| Correct policy source | 15/15 |

### Recommended Action Distribution

| Recommended Action | Count |
|---|---:|
| Auto-renew setup call and grace extension | 4 |
| 15% loyalty discount | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies | 1 |

Every generated brief used `retention_offers_policy.txt` as its policy source.

The actual risk-band distribution differs from the assignment's reference distribution because the final model probabilities determine the risk bands. The recommendations were validated against the specified business rules using the generated subscriber facts.

### Output File

`outputs/retention_briefs.jsonl`

Each line contains subscriber facts and a validated structured retention brief.

The generated output was checked for:

- Exactly 15 records.
- Correct subscriber IDs.
- Correct risk bands.
- Correct policy source.
- Recommendations consistent with the business rules.

**Retention Copilot validation: PASSED.**

---

# Limitations and Next Steps

## Limitations

1. **Synthetic Data:** The project uses synthetic TataPlay subscriber, recharge and ticket data. Real customer behaviour may differ from the generated patterns.

2. **Single Time Window:** Churn features use a fixed six-month observation window. Seasonal behaviour and changing subscriber patterns may not be fully captured.

3. **Deterministic Mock LLM:** The default mock LLM provides deterministic responses and does not represent the full reasoning and language capabilities of a production LLM.

4. **Test-Set-Based Priority List:** The 15-subscriber retention priority list is derived from test-set subscribers with known historical outcomes. A production implementation must score current active subscribers without access to future churn labels.

5. **Thin Retrieval-Threshold Margin:** The difference between the lowest answerable and highest unanswerable similarity scores is narrow. More evaluation questions are required to establish a robust retrieval threshold.

## Next Steps

- Validate the churn model using real historical subscriber data.
- Introduce time-based validation and monitoring for model drift.
- Evaluate retention campaign effectiveness using controlled experiments.
- Improve ticket classification using a production LLM and a larger labelled dataset.
- Expand the RAG evaluation dataset and test alternative embedding models.
- Persist the vector database for production use.
- Integrate the Retention Copilot with customer relationship management systems.
- Add human approval for high-impact retention actions.
- Monitor recommendation accuracy, customer response and revenue saved.

---

## Conclusion

The Tata Play Capstone Project demonstrates an end-to-end customer analytics and retention workflow combining machine learning, customer segmentation, regression, SQL, semantic retrieval and LLM-assisted decision support.

The project successfully generated churn predictions, actionable customer segments, revenue-at-risk priorities, policy-grounded answers and 15 validated retention briefs.

The solution provides a foundation for a more advanced, production-ready customer retention platform.

## Project Dashboard Visuals

### 1. Churn Prediction
![Churn Prediction](assets/01_churn_prediction.png)

### 2. Customer Segmentation
![Customer Segmentation](assets/02_customer_segmentation.png)

### 3. RAG Evaluation
![RAG Evaluation](assets/03_rag_evaluation.png)

### 4. Retention Copilot
![Retention Copilot](assets/04_retention_copilot.png)
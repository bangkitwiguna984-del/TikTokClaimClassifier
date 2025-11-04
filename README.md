# TikTok Claim vs. Opinion Classifier

This repository contains the code and notebooks for a machine learning project aimed at classifying TikTok videos as containing either a **claim** or an **opinion**. The primary goal is to assist content moderators by automatically triaging videos, allowing them to prioritize reviewing "claim" videos that are more likely to contain misinformation.

This project follows a standard data science workflow, documented across three separate notebooks:
1.  **Explortory Data Analysis (EDA)**
2.  **Initial Modeling (Logistic Regression)**
3.  **Final Modeling (Random Forest & XGBoost)**

---

## Project Narrative & Process

The project began with a clear business objective: to build a classifier that could automate the initial moderation triage. The key metric for success was identified as **Recall**, as the primary goal is to "catch" as many claim-containing videos as possible, even if some opinions are misclassified (false positives).

### 1. Exploratory Data Analysis (`tiktok_eda.ipynb`)

The first step was a deep dive into the dataset (`tiktok_dataset.csv`). Key findings from the EDA included:
* **Data Cleaning**: The dataset contained 19,382 entries, with 298 missing values that were subsequently dropped, leaving 19,084 clean records for analysis.
* **Engagement Skew**: Video engagement metrics (views, likes, shares, comments) are heavily right-skewed, indicating that most videos have low engagement, while a few go viral.
* **Key Insights**:
    * **Claims vs. Views**: Videos classified as "claims" had a significantly higher median view count (501,555 views) compared to "opinion" videos (4,953 views).
    * **Author Status**: Authors with "active" status were more likely to post opinions, whereas "banned" or "under review" authors posted a higher proportion of claims.
    * These initial findings suggested that video engagement and author status would be strong predictors for the model.

<img width="605" height="453" alt="image" src="https://github.com/user-attachments/assets/f240f70b-c460-45cf-bc39-69c1469cd859" />


<img width="868" height="545" alt="image" src="https://github.com/user-attachments/assets/6840965c-4969-4abe-ab9f-9b735f1a98a8" />


### 2. Initial Model: Logistic Regression (`tiktok_logistic_regression.ipynb`)

As a baseline, a Logistic Regression model was developed. This initial attempt proved insufficient for the task.

* **Result**: The model performed poorly, failing to capture the complex, non-linear patterns in the data. It resulted in a high number of false negatives, **missing 36% of claim-containing videos**.
* **Conclusion**: This failure highlighted the need for more complex, tree-based models that could better handle the nuanced differences between claims and opinions.

### 3. Final Model: XGBoost Classifier (`tiktok_classifier.ipynb`)

This notebook details the final, successful modeling process using the **PACE (Plan, Analyze, Construct, Execute)** framework.

* **Feature Engineering**: New features, such as `transcription_length`, were created. Categorical features like `verified_status` and `author_ban_status` were one-hot encoded to be used in the tree-based models.
* **Model Selection**: Both a Random Forest and an XGBoost classifier were trained and tuned using `GridSearchCV`.
* **Champion Model**: The **XGBoost Classifier** was the champion model, demonstrating exceptional performance on the validation set, with a recall score of 99.2%.

---

## Final Model Results

The champion XGBoost model was evaluated on a held-out test set to confirm its real-world performance.

* **Accuracy**: 99.6%
* **Precision**: 99.6%
* **Recall**: 99.7%
* **F1-Score**: 99.6%

<img width="516" height="432" alt="image" src="https://github.com/user-attachments/assets/82e403bb-506c-491e-976c-48b6d6a7d854" />


The model's most predictive features were confirmed to be the audience engagement metrics:
1.  `video_view_count`
2.  `video_like_count`
3.  `video_share_count`

<img width="636" height="470" alt="image" src="https://github.com/user-attachments/assets/45f74ec6-6845-4fa0-8778-c962215dcc0b" />

<img width="785" height="620" alt="image" src="https://github.com/user-attachments/assets/3504c3fb-f347-426b-a926-0a05431e8516" />


### Conclusion

The final XGBoost model successfully meets the project's objective. With a test set recall of 99.7%, it can accurately and reliably identify claim-containing videos, enabling TikTok's moderation teams to prioritize their workflow and address potential misinformation more efficiently.

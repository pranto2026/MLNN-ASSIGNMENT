# GenAI prompt-evidence plan (write your own prompts; retain real outputs)

The assignment requires a genuine comparison of ChatGPT and Claude. Do not paste the assignment brief into either tool. Use focused prompts that describe the task and the dataset without copying the brief wording. Save the actual prompt and full output from each tool.

Suggested task sequence:
1. Dataset audit and cleaning: ask each tool to inspect column types, inconsistent numeric encodings, target labels, missingness, invalid measurements, and propose transparent cleaning rules without deleting valid rows.
2. EDA: ask for at least three labelled, interpretable plots and a short explanation of the class distribution, feature distributions, missingness and correlations.
3. Model implementation: ask for reproducible Random Forest and XGBoost pipelines with imputation fitted only on training data, stratified train/test splits, and fixed random seeds.
4. Model evaluation: ask for stratified cross-validation hyperparameter tuning, confusion matrices, ROC curves, and accuracy, precision, recall, F1, ROC-AUC and balanced accuracy.
5. Critical review: ask the tool to identify possible leakage, overfitting, incorrect assumptions and weaknesses in its own code.

Comparison table to complete only after both tools have actually been run:
| Task | ChatGPT evidence | Claude evidence | Which was stronger? | Specific reason |
|---|---|---|---|---|
| Dataset modification | [actual result] | [actual result] | [your judgement] | [evidence] |
| EDA | [actual result] | [actual result] | [your judgement] | [evidence] |
| Model implementation | [actual result] | [actual result] | [your judgement] | [evidence] |
| Model performance | [actual result] | [actual result] | [your judgement] | [evidence] |

Do not declare a winner just because one tool produced longer code. Compare correctness, completeness, reproducibility, clarity, and whether the code runs and produces valid outputs.

# MLNN 2026A Assignment Support

## Included
- `ml_nn_assignment.py`: reproducible data-cleaning, EDA, Random Forest and XGBoost workflow.
- Run outputs are generated in `assignment_outputs/`.

## Setup
```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl
```

## Run
```bash
python ml_nn_assignment.py --data MLNN_assignment_data_2026A.xlsx
```

## Important academic/reproducibility notes
1. Inspect and justify the data-validation rules before final submission. In particular, zero values for glucose, blood pressure, skin thickness, insulin and BMI are treated as missing because they are not physiologically plausible measurements in this context. Pregnancies equal to zero is retained.
2. The code keeps rows with missing predictors and imputes them inside each training pipeline. This prevents test-set information from being used to fit the imputer.
3. The target is mapped from the encodings present in the workbook to 0/1. Unknown target labels, if any, are counted in `data_audit.json`.
4. The script uses stratified 80:20 and 70:30 splits and tunes each model on training data only using 3-fold stratified cross-validation and ROC-AUC.
5. Review the resulting metrics and plots; do not claim a model is universally superior based on one split.
6. The comparison with Claude must be based on your own actual Claude prompts and outputs. Do not invent Claude results. Save genuine screenshots/exported chat evidence in the required AI evidence PDF.
7. Replace student name, student ID and GitHub URL placeholders in the report before submission. Check the final repository runs from a clean environment.

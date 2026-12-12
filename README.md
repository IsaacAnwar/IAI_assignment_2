# French property sales, 2025

Introduction to Artificial Intelligence, Assignment 2

The target is the euro price of a Vente bundle. The key is the pair
id_mutation and numero_disposition. Load both as strings to keep leading zeros.

## Run the submitted model

Use Python 3.12 in a clean environment. Extract code.zip into its own folder.
The zip includes model.joblib and test.csv. For a Git clone, get code.zip from
the private release or rebuild both files using the next section.

    python -m pip install -r requirements.txt
    python evaluate.py

This runs offline after installation. The script reads test.csv beside it
and replaces predictions.csv there. Columns are id_mutation, numero_disposition
and prediction. The input must contain the original DVF fields. It can have a
blank or absent valeur_fonciere. The grader can replace test.csv with another
file of eligible sales. The script ignores other transaction types and never
filters predictions using a price.

For the supplied December file, run these checks.

    python score.py

This command requires known prices. It matches keys before computing
errors and writes test_results.csv. MRE is a fraction. Mean error is predicted
minus recorded euros. The 20% column counts errors relative to the recorded price.

## Reproduce training

Run these commands in the project folder. Use a separate copy if you want to
keep the supplied files unchanged. Training uses several GB of RAM.

    python split.py
    python train.py
    python evaluate.py
    python score.py

Put the course's 2025 DVF file (Moodle link: https://ecampus.esade.edu/mod/url/view.php?id=5916097)
next to the code as dvf.csv.gz.

split.py writes development.pkl for January through November and test.csv for
December, with all 40 original columns. train.py uses January through June as a
fixed reference table. It runs a GridSearchCV over linear regression, a decision tree and random
forests with 3-fold cross-validation, scored on RMSE and MRE, and refits the
model with the lowest mean validation RMSE. The fold scores are in validation.csv.
feature_sets.csv compares three feature sets with cross_val_score, and
feature_importances.csv and feature_importances.png show the importances of the
selected model. Model fitting uses seed 42. A new run can differ slightly
across systems. Only open model and pickle files from a trusted source.

## Course material

- [Assignment brief](https://ecampus.esade.edu/mod/resource/view.php?id=5739604)
- [Lecture 6](https://ecampus.esade.edu/mod/folder/view.php?id=5739481) and [Lyon practice](https://ecampus.esade.edu/mod/folder/view.php?id=5739484) cover data cleaning, aggregation and earlier postcode prices.
- [Lecture 14](https://ecampus.esade.edu/mod/folder/view.php?id=5739508) and [Lecture 15](https://ecampus.esade.edu/mod/folder/view.php?id=5739514) cover errors, holdouts, cross-validation, GridSearchCV (slides 23 to 29) and comparing several models in one param_grid.
- [Lecture 17](https://ecampus.esade.edu/mod/folder/view.php?id=5739520), [Practice 19](https://ecampus.esade.edu/mod/folder/view.php?id=5739529) and the [sklearn reference](https://ecampus.esade.edu/mod/resource/view.php?id=5739619) cover trees, random forests and their parameters.

## AI use

OpenAI Codex wrote the Python code, ran the experiments and drafted the
report using the Moodle materials and the assigned dataset. The group should
verify the analysis and put the report in its own words before submitting.

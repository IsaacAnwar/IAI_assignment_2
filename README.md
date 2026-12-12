# French property sales, 2025

Introduction to Artificial Intelligence, Assignment 2

The target is the euro price of a Vente bundle. The key is the pair
id_mutation and numero_disposition. Load both as strings to keep leading zeros.

## Run the submitted model

Use Python 3.12 in a clean environment. Extract code.zip into its own folder.
The zip includes model.joblib and test.csv. For a Git clone, rebuild both files
using the next section.

    python -m pip install -r requirements.txt
    python evaluate.py

This runs offline after installation. The script reads test.csv beside it
and replaces predictions.csv there. Columns are id_mutation, numero_disposition
and prediction. The input must contain the original DVF fields. It can have a
blank or absent valeur_fonciere. The grader can replace test.csv with another
file of eligible sales. The script ignores other transaction types and never
filters predictions using a price.

For the supplied December file, run these checks.

    python check_bundles.py
    python score.py

The second command requires known prices. It matches keys before computing
errors and writes test_results.csv. MRE is a fraction. Mean error is predicted
minus recorded euros. The 20% column counts errors relative to the recorded price.

## Reproduce training

Run these commands in the project folder. Use a separate copy if you want to
keep the supplied files unchanged. Training uses several GB of RAM.

    python download.py
    python split.py
    python train.py
    python evaluate.py
    python score.py

download.py checks the SHA-256 digest of the [assigned DVF file](https://www.data.gouv.fr/api/1/datasets/r/b3a0c6d2-2a5a-45a3-81a8-9e860caf5e14).
If needed, download the [October 2026 snapshot](https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres-geolocalisees/20261020-114721/full-2025.csv.gz)
as dvf.csv.gz next to the scripts and run download.py to verify it.

split.py writes development.pkl for January through November and test.csv for
December, with all 40 original columns. features.py takes the local prices for
each month from earlier months only. January through March only supply those
prices, so fitting starts in April. train.py trains each model up to one month
and tests it on the next, for September, October and November. Among the models
within 1% of the lowest average RMSE, it saves the one with the lowest MRE. That
is the average of two random forests, one trained on the price and one on its
logarithm. The scores are in validation.csv. Model fitting uses seed 42. A new
run can differ slightly across systems. Only open model and pickle files from a
trusted source.

## Explore the data and the errors

analysis.ipynb has the exploration, the error analysis and the code for every
figure in the report. It is saved with its output. To run it again, finish the
training steps above first and install two more packages.

    python -m pip install matplotlib==3.11.2 jupyter
    jupyter notebook analysis.ipynb

## Course material

- [Assignment brief](https://ecampus.esade.edu/mod/resource/view.php?id=5739604)
- [Lecture 6](https://ecampus.esade.edu/mod/folder/view.php?id=5739481) and [Lyon practice](https://ecampus.esade.edu/mod/folder/view.php?id=5739484) cover data cleaning, aggregation and earlier postcode prices.
- [Lecture 14](https://ecampus.esade.edu/mod/folder/view.php?id=5739508) and [Lecture 15](https://ecampus.esade.edu/mod/folder/view.php?id=5739514) cover errors, holdouts and cross-validation.
- Lecture 18 covers k-nearest neighbours, also for regression.
- [Lecture 17](https://ecampus.esade.edu/mod/folder/view.php?id=5739520), [Practice 19](https://ecampus.esade.edu/mod/folder/view.php?id=5739529) and the [sklearn reference](https://ecampus.esade.edu/mod/resource/view.php?id=5739619) cover trees, random forests and their parameters.

## AI use

OpenAI Codex wrote the first version of the Python code and the report using the
Moodle materials and the assigned dataset. Claude then added the nearby sales
features, the monthly validation, the second forest and the notebook, and
rewrote the report.

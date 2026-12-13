# French property sales in 2025

Group K, Introduction to Artificial Intelligence, Assignment 2

## Run the submitted model

Use Python 3.12. Extract the entire code.zip into a new directory. Both
model.joblib and test.csv are included in the release archive. If you cloned
the repository, download [the release](https://github.com/IsaacAnwar/IAI_assignment_2/releases/latest)
or follow the training instructions below.

    python -m pip install -r requirements.txt
    python evaluate.py

The script reads test.csv beside it and writes predictions.csv in the same
directory. Each Vente bundle gets one prediction in euros. Read id_mutation
and numero_disposition as strings to keep leading zeros. Replace test.csv with
another eligible extract to score other sales. The script ignores the price
column and also works without it. It does not need the training data or an
internet connection after installation.

For the supplied December file, run the following command to match predictions
to recorded prices and produce test_results.csv.

    python score.py

MRE is a fraction. Mean error is predicted price minus recorded price. The
20% column is the fraction within 20% of the recorded sale price.

## Reproduce the analysis

Download the [Moodle dataset](https://ecampus.esade.edu/mod/url/view.php?id=5916097)
or [the exact 2025 snapshot](https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres-geolocalisees/20261020-114721/full-2025.csv.gz).
Save it as dvf.csv.gz next to the scripts. Use a separate directory if you
want to preserve the supplied test file, fitted forests and results.

    python split.py
    python train.py
    python evaluate.py
    python score.py

The split writes development.pkl for January through November and test.csv
with all 40 original fields for December. The script uses several GB of RAM.
Only open trusted model and pickle files.

For each month from April onwards, we calculate local prices from earlier
months. January through March only supply reference sales. We train on April
through August to predict September, then extend the training period by one
month for each of October and November. Each transaction stays in one month.

GridSearchCV compares minima of 5, 10 and 20 sales per leaf on the same
monthly splits. validation.csv includes the other models, the separate
forests and their average. We compare mean relative error among candidates
within 1% of the lowest mean validation RMSE. The selected pair uses ten
sales per leaf. feature_sets.csv compares inputs at the same settings.
feature_importances.csv lists the importance of each input for each forest.
Both forests use seed 42. Rerunning training on a different system can
produce slightly different results, particularly with tied neighbour distances.

We use approximate distances to find 50 earlier sales in the same property
group. We rank them by the absolute log ratio of sizes plus a distance
penalty of up to 0.3. We use both the 10 closest sales and the 10 best
matches under that ranking. For sales missing coordinates the code uses
zero coordinates and a missing-location indicator. The neighbours in these
cases are a common fallback for the group and have no geographic meaning.

Open analysis.ipynb after running the scripts to reproduce the figures and
error analysis. To run it in the same environment use the following commands.

    python -m pip install jupyter
    python -m jupyter notebook analysis.ipynb

## Course material

[Assignment brief](https://ecampus.esade.edu/mod/resource/view.php?id=5739604)
and [Lyon practice](https://ecampus.esade.edu/mod/folder/view.php?id=5739484)
cover the sale data and earlier prices. [Lecture 14](https://ecampus.esade.edu/mod/folder/view.php?id=5739508)
and [Lecture 15](https://ecampus.esade.edu/mod/folder/view.php?id=5739514)
cover model evaluation and selection. [Lecture 17](https://ecampus.esade.edu/mod/folder/view.php?id=5739520),
[Lecture 18](https://ecampus.esade.edu/mod/folder/view.php?id=5739526)
and [Practice 19](https://ecampus.esade.edu/mod/folder/view.php?id=5739529)
cover forests, neighbours and feature importance. The log-price comparison
and grouped permutation check extend those exercises.

## AI use

The group used Codex and Claude to draft and revise code and report text,
run model comparisons and check the submission files.

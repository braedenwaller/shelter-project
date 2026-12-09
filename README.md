# Who Waits Longest?

A Streamlit app for CMSE 830 (Fall 2026) about how long dogs and cats wait at Austin Animal Center, and which new arrivals are likely to wait a long time.

**Question:** Which dogs and cats wait longest for a home, and can we tell on the day they arrive?

**Audience:** Shelter staff and foster coordinators deciding which new arrivals need early help, such as a featured listing or foster outreach.

## What's new in the final project

The midterm described past waits. The final adds a model that uses only what staff know on intake day to predict whether an animal will still be in care more than 30 days later.

- **Models compared:** a dog-vs-cat baseline, logistic regression, random forest and gradient boosting.
- **Time-based validation:** train on 2013-2022, choose every setting on 2023, and test once on animals that arrived from January 2024 to April 2025.
- **Result:** gradient boosting reaches a test AUC of 0.75, versus 0.70 for logistic regression and 0.49 for the dog-vs-cat rule. It flags about 1 in 5 arrivals, and 61% of flagged animals stayed over 30 days, against a 29% base rate.
- **A leak found and removed:** names starting with `*` are given by the shelter after intake. Including them inflates validation AUC from 0.70 to 0.77, so the model uses only owner or tag names.
- **Change over time:** long stays rose from 19% (2013-2022) to 31% (2023). The final model uses intake year and is recalibrated on 2023, chosen by comparing options on validation data.
- **Error analysis:** which long stays the model misses, how well it works for each group, what it relies on, and whether a black coat matters once other factors are held fixed.

## How to run the app

The app runs on your own computer. This needs Python 3.10 or newer. Open a terminal and run these four commands, one at a time:

```
git clone https://github.com/braedenwaller/shelter-project.git
cd shelter-project
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens in your browser at http://localhost:8501. To stop it, press Ctrl+C in the terminal.

The cleaned data and the trained model are included in this repository, so nothing else needs to be downloaded. If `python` is not found, try `python3` instead.

To rebuild everything from the original files (optional, about 7 minutes):

```
python src/download_data.py
python src/prepare_data.py
python src/train_models.py
```

`notebooks/01_data_quality_and_eda.ipynb` reads the original files, so run `python src/download_data.py` before rerunning it. Both notebooks are saved with their outputs, so they can also be read on GitHub without running anything.

## Data

Two public tables from the City of Austin Open Data Portal, downloaded October 21, 2026. They cover October 2013 to May 2025.

- [Austin Animal Center Intakes](https://data.austintexas.gov/d/wter-evkm): 173,812 rows
- [Austin Animal Center Outcomes](https://data.austintexas.gov/d/9t4d-g238): 173,775 rows

Each row of the cleaned data is one stay: one intake matched to the outcome that ended it. The main steps were:

- Matching each intake to the next outcome for the same animal, because 13,421 animals came in more than once.
- Keeping stays with no outcome yet. For the model, the 1,086 that had already passed 30 days count as long stays.
- Converting ages from text to days, and treating "0 years" and negative ages as unknown.
- Keeping dogs and cats only.
- Using only facts known on intake day as model inputs.

The app's Data & decisions tab and the two notebooks explain each step.

## Files

- `app.py`: the Streamlit app (descriptive tabs)
- `model_tabs.py`: the risk tool, model evaluation and error analysis tabs
- `src/download_data.py`: downloads the original data files
- `src/prepare_data.py`: cleans them into `data/processed/stays.parquet`
- `src/features.py`, `src/models.py`, `src/train_models.py`: modeling table, models, and the full experiment
- `notebooks/01_data_quality_and_eda.ipynb`: data quality checks and exploration
- `notebooks/02_modeling.ipynb`: modeling decisions and results
- `data/processed/`: the cleaned data, and `model/` with the trained model and all results

## Limitations

- This is one shelter. Austin releases 96% of its dogs and cats alive, which is higher than many shelters.
- The model ranks risk; it does not explain why an animal waits. None of the comparisons are causal.
- It assumes the near future looks like the recent past. On the test period it under-predicted dogs (27% vs 30%) and over-predicted cats (33% vs 29%), so it should be recalibrated each year.
- A 30-day stay mixes very different animals, such as kittens growing up in foster care and adult dogs nobody picks.
- 29% of stays end in a transfer to a rescue group, and the data doesn't show what happened after.

## AI use

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).

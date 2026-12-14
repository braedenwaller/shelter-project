# Who Waits Longest?

A Streamlit app about how long dogs and cats stay at Austin Animal Center, and whether a long stay can be predicted on the day an animal arrives. CMSE 830, Fall 2026.

The intended users are shelter staff deciding which new arrivals may need extra help, such as foster outreach or a featured listing.

The midterm version described past stays. The final version adds a model that predicts whether a new arrival will stay more than 30 days, using only information known at intake.

## How to run

Requires Python 3.10 or newer. Run these commands in a terminal, one at a time:

```
git clone https://github.com/braedenwaller/shelter-project.git
cd shelter-project
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501. Press Ctrl+C in the terminal to stop it. If `python` is not found, use `python3`.

The cleaned data and trained model are included. To rebuild them from the original files (about 7 minutes):

```
python src/download_data.py
python src/prepare_data.py
python src/train_models.py
```

## Data

Two tables from the City of Austin Open Data Portal, downloaded October 21, 2026, covering October 2013 to May 2025:

- [Austin Animal Center Intakes](https://data.austintexas.gov/d/wter-evkm)
- [Austin Animal Center Outcomes](https://data.austintexas.gov/d/9t4d-g238)

Each intake was matched to the outcome that ended it, giving one row per stay. Only dogs and cats are kept. Stays with no outcome yet are kept, and those already past 30 days count as long stays.

## Model

Models were trained on 2013-2022, tuned on 2023, and tested on January 2024 to April 2025. Gradient boosting was the best model, with a test AUC of 0.75, compared to 0.70 for logistic regression and 0.49 for a dog-vs-cat baseline.

## Limitations

- Data from one shelter only.
- The results show patterns, not causes.
- The model assumes the near future looks like the recent past, so it would need to be recalibrated each year.
- Transfers to rescue groups are counted as outcomes, but what happened after is unknown.

## AI use

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).

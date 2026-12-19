# Lahore Air Quality Prediction System

Data Science Semester Project, BSCS-F23 (VII), Air University, Aerospace and Aviation Campus, Kamra.
Instructor: Mustajab Hussain.

**Team (registration numbers):** Maiza Fatima (235205), Aatiqa Qadeer (235125), Tayyaba Shaheen (235161).

**Project owner:** Maiza Fatima (235205).

The system downloads two years of hourly air quality and weather data for Lahore, cleans it, trains prediction models, and publishes a next-day PM2.5 forecast and PM2.5 health category on a website. The forecast runs every day automatically (GitHub Actions). A browser page lets users enter their own values and get a prediction, and a history page compares past forecasts with what actually happened.

## Links

- Live website: https://235205-cmyk.github.io/lahore-aqi-alert/
- Project report: `Lahore_AQI_DS_Semester_Project_Report.pdf`
- Presentation: `DataScience_SemesterProject.pptx`
- Power BI file: `DS Semester Project.pbix`

## Problem and users

Smog in Lahore (November to February) affects health, schools and outdoor work. Residents need to know whether the next day will be safe, and what to do. Intended users: citizens, parents and schools, outdoor workers, and policymakers.

## Algorithms

Only algorithms from the course's permitted list are used for the predictive models.

| Task | Permitted models used | Benchmarks (not models) |
|---|---|---|
| Next-day PM2.5 (regression) | Linear Regression (final model), Random Forest, KNN | "Tomorrow = today" |
| Next-day PM2.5 health category (classification) | Decision Tree (final model), Logistic Regression, KNN | Majority class, "same category as today" |

K-Means clustering: daily PM2.5, PM10 and NO2 are standardized and grouped into three relative pollution regimes. Groups are named by their mean PM2.5; they are exploratory clusters, not official AQI categories and not next-day predictions.

Preprocessing: linear interpolation for short gaps (up to 3 hours), daily averages, lag and rolling features, standard scaling fitted on training data only, and a time-based 80/20 split (no shuffling, so no future data leaks into training). The summer evaluation uses the fixed two-year window ending 31 October 2026. Since each row predicts the following day, feature rows end on 30 October and the held-out test remains 146 days; later daily updates do not silently change the reported summer test. Evaluation: RMSE, MAE, R², accuracy, precision, recall, F1 and confusion matrices.

## Folder structure

```
Lahore_AQI_Project/
├── .github/workflows/daily.yml   Daily automatic update (GitHub Actions)
├── aqi.py                        Shared 2024 EPA-reference PM2.5 bands and advice (one rule for all scripts)
├── 01_download_data.py           Downloads hourly air quality and weather data (Open-Meteo)
├── 02_clean_data.py              Cleans data, daily values, features and targets
├── 03_eda.py                     Exploratory analysis and charts
├── 04_models.py                  Summer test (80/20 split): regression and classification
├── 05_winter_test.py             Winter test (Nov 2025 to Feb 2026) and Power BI results file
├── 06_predict_tomorrow.py        Daily forecast, forecast history, website files
├── 07_kmeans_clustering.py       Unsupervised grouping into three relative pollution regimes
├── run_daily.bat                 Local daily run on Windows (optional)
├── requirements.txt              Python packages
├── data/                         Downloaded and cleaned data, results, forecast history
├── figures/                      Charts used in the report
├── docs/                         Website (GitHub Pages serves this folder)
│   ├── index.html                Home: tomorrow's alert
│   ├── predict.html              Enter values and get a prediction (runs in the browser)
│   ├── history.html              Calendar of past forecasts vs actual values
│   ├── data.html, analysis.html  Data and EDA
│   ├── model-results.html        Model results and Power BI dashboard
│   └── about.html                Project, method and team
├── DS Semester Project.pbix      Power BI Desktop file
├── Lahore_AQI_DS_Semester_Project_Report.pdf   Project report
└── DataScience_SemesterProject.pptx            Presentation
```

## Run it on your computer

Open the project folder in VS Code, open the terminal, and run (in this order):

```
pip install -r requirements.txt
python 01_download_data.py
python 02_clean_data.py
python 03_eda.py
python 04_models.py
python 05_winter_test.py
python 06_predict_tomorrow.py
```

Then open `docs/index.html` with VS Code Live Server (or the GitHub Pages link).

## Example

Open the **Predict** page and click **Fill an example**. The page fills in sample values, then click **Predict**. The result shows the predicted PM2.5 (µg/m³), the AQI category, the advice, and a note if the two models disagree.

## Daily automatic update

`.github/workflows/daily.yml` runs every day at 08:00 Pakistan time (03:00 UTC). It:
1. downloads the latest data (up to yesterday),
2. rebuilds the cleaned dataset,
3. retrains the models and writes tomorrow's forecast,
4. runs K-Means clustering and refreshes its graph and downloadable CSV outputs,
5. fills in the actual PM2.5 for past forecasts and appends today's forecast to `data/forecast_history.csv`,
6. commits the updated `data/` and `docs/` folders, so GitHub Pages publishes the new version.

It can also be started by hand from the **Actions** tab (**Run workflow**). The computer does not need to be on.

## Automated validation

The `Project validation` GitHub Actions workflow checks Python syntax, rebuilds the cleaned dataset, runs exploratory analysis and K-Means clustering, trains and evaluates the summer and winter models, and validates the generated project data and model files. It runs on pull requests targeting `main` and pushes to `main`.

## Deploy with GitHub Pages

1. Create a public repository, for example `lahore-aqi-alert`.
2. Upload the **contents** of this folder to the repository root (so `.github` and `docs` are at the top level).
3. In **Settings > Pages**, choose **Deploy from a branch**, branch `main`, folder `/docs`, and save.
4. The site is then live at `https://<username>.github.io/lahore-aqi-alert/`.

## Results summary

Summer test (146 days): Linear Regression RMSE 15.42 µg/m³ (baseline 17.40, R² 0.31). Winter test (120 days): Linear Regression RMSE 25.20 (baseline 26.53, R² 0.72).

Classification results are regenerated for the six-category system by the training workflow. The Model Results page reads the generated CSV tables, so its displayed classification metrics stay aligned with the latest model run. The new six-category metrics should be used instead of the old four-category scores.

## Limitations

- Air quality values are modelled (Copernicus CAMS), not measured at ground stations.
- Only weather and past pollution values are used. Traffic and industrial emissions are not included.
- Winter results come from one season. The Good class has no observations: the lowest daily PM2.5 in the current cleaned dataset is about 12.25 µg/m³, above the project's Good cutoff of 9.0. A classifier cannot learn a class absent from its training labels. Do not create synthetic Good days or raise the cutoff just to make the dashboard show green; collect real low-pollution observations first.
- The project uses current 2024 EPA PM2.5 concentration breakpoints as a reference for six daily PM2.5 categories. This is not a complete official AQI calculation because the project uses CAMS modelled daily averages and does not calculate all pollutant sub-indices. The Good class has no observations because the lowest daily PM2.5 is about 12.25 µg/m³; the model cannot learn Good until real observations at or below 9.0 µg/m³ are collected.

## Power BI

`DS Semester Project.pbix` is the Power BI Desktop file. It reads `data/lahore_daily_clean.csv` and `data/model_results_powerbi.csv`. After the data changes, open the file and choose **Home > Refresh**.

## PM2.5 category reference

The six concentration bands follow the current US EPA PM2.5 AQI breakpoints (24-hour concentration reference): [EPA AQI Breakpoints](https://aqs.epa.gov/aqsweb/documents/codetables/aqi_breakpoints.html). The project reports a PM2.5-based health category only; it does not calculate the full multi-pollutant AQI.

## Data source

Open-Meteo Air Quality API and Historical Weather API (https://open-meteo.com). Copernicus Atmosphere Monitoring Service (CAMS) model data.

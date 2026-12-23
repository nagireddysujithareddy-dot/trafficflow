# TrafficFlow: Intelligent Traffic Congestion Prediction System

Predicts the congestion level (Low, Moderate, High, Severe) of each road one hour ahead.
The full write-up is in `docs/TrafficFlow_Report.docx`.

## Run it

    python -m pip install -r requirements.txt
    python main.py all                    # simulate, train, predict, analyse, draw charts
    python -m streamlit run app.py        # dashboard
    python -m unittest -v                 # tests

Other commands: `simulate`, `train`, `predict --at "2026-03-31 17:00"`, `analyse`,
`charts`, `import-csv FILE`.

## Data

The included data is **simulated** for a fictional city. To use real sensor data, run
`python main.py import-csv FILE` and then `train`. The CSV needs the columns `segment_id`
(S01 to S08), `timestamp` (YYYY-MM-DD HH:MM), `volume` (vehicles per hour) and `speed`
(km/h), with at least 14 days of hourly rows. Importing replaces the stored traffic data.
`sample_traffic_data.csv` shows the format; it is simulated too. You can also upload a CSV in
the dashboard sidebar.
Edit `default_network()` in `trafficflow/models.py` to describe your own roads.

## Databases

- SQL: SQLite, in `data/traffic.db`
- NoSQL: JSON document store with MongoDB-style queries, in `data/nosql/`.
  To use a MongoDB server instead, install `pymongo`, then enter the connection URI in the dashboard sidebar or set
  `TRAFFICFLOW_MONGO_URI`.
  Tested against a local MongoDB 9.0 server.

The SQLite database is created automatically if `data/` is missing: run `python main.py all`,
or open the dashboard and press **Set up**. If you upgrade scikit-learn, run
`python main.py train` again, because saved models only load in the version that made them.

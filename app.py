"""Streamlit dashboard. Start it with: python -m streamlit run app.py"""

import inspect
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from trafficflow.exceptions import StorageError, TrafficFlowError
from trafficflow.models import CongestionLevel
from trafficflow.nosql_store import JsonDocumentStore, copy_collections, describe_fields
from trafficflow.service import COLLECTIONS, MIN_HOURS_TO_TRAIN, TrafficFlowSystem
from trafficflow.sql_store import QUERIES

ICONS = {"Low": "🟢 Low", "Moderate": "🟡 Moderate", "High": "🟠 High", "Severe": "🔴 Severe"}
LEVEL_NAMES = [level.label for level in CongestionLevel]
LEVEL_BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # light = low, dark = severe
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
INCIDENTS = ["None", "Minor", "Major", "Severe"]
BLUE = "#257de0"

st.set_page_config(page_title="TrafficFlow", page_icon="🚦", layout="wide")
st.title("🚦 TrafficFlow")
st.caption("Intelligent Traffic Congestion Prediction System: forecasts each road one hour ahead")


def table(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def predict_tab(system):
    st.subheader("Enter the current road conditions")
    roads = system.sql.segments()
    with st.form("conditions"):
        left, middle, right = st.columns(3)
        with left:
            sid = st.selectbox("Road", list(roads), format_func=lambda s:
                               f"{roads[s].name} (capacity {roads[s].capacity:,}/hour)")
            day = st.selectbox("Day", DAYS)
            hour = st.selectbox("Current hour", range(24), index=17,
                                format_func=lambda h: f"{h:02d}:00")
        with middle:
            volume = st.number_input("Vehicles per hour", 0, 20000, 4500, step=50)
            speed = st.number_input("Average speed (km/h)", 0.0, 150.0, 68.0, step=1.0)
        with right:
            rain = st.number_input("Rain (mm in the last hour)", 0.0, 100.0, 0.0, step=0.5)
            incident = st.selectbox("Incident on the road", INCIDENTS)
        submitted = st.form_submit_button("Predict next hour", type="primary")
    if submitted:
        st.session_state.pop("manual", None)
        st.session_state["manual"] = system.predict_manual(
            sid, DAYS.index(day), hour, int(volume), float(speed), float(rain),
            INCIDENTS.index(incident))
    result = st.session_state.get("manual")
    if not result:
        return
    st.subheader(f"{result['road']}, {(result['hour'] + 1) % 24:02d}:00")
    a, b, c = st.columns(3)
    a.metric("Predicted congestion", ICONS[result["label"]])
    b.metric("Congestion now", ICONS[result["level_now"]])
    c.metric("Model confidence", f"{result['confidence']:.0%}")
    if result["unusual"]:
        st.warning(f"With this much traffic, this road usually moves at about "
                   f"{result['expected_speed']:.0f} km/h. The speed you entered is very different, so this "
                   "prediction is less reliable.")
    st.caption("Saved to the SQL table manual_prediction and the NoSQL collection traffic_events.")


def forecast_tab(system):
    hours = system.forecast_hours()
    evening = [i for i, t in enumerate(hours) if t.hour == 17 and t.weekday() < 5]
    at = st.selectbox("Forecast from this hour (later readings are hidden from the model)",
                      hours, index=evening[-1] if evening else len(hours) - 1,
                      format_func=lambda t: t.strftime("%a %d %b %Y, %H:%M"))
    if st.button("Forecast all roads", type="primary"):
        st.session_state["forecast"] = system.predict_next_hour(at)
    forecast = st.session_state.get("forecast")
    if forecast is None:
        st.info("Press the button to forecast every road one hour ahead.")
        return
    busy = forecast["predicted"].isin(["High", "Severe"]).sum()
    st.metric("Roads expected to be congested", f"{busy} of {len(forecast)}")
    table(forecast.assign(level_now=forecast["level_now"].map(ICONS),
                          predicted=forecast["predicted"].map(ICONS),
                          actual=forecast["actual"].replace(ICONS)))
    st.subheader("Alerts")
    alerts = system.sql.alerts()
    if alerts.empty:
        st.write("No alerts.")
    else:
        table(alerts)


def history_tab(system):
    st.subheader("Predictions made from the form")
    history = system.sql.manual_predictions()
    if history.empty:
        st.info("Nothing yet. Make a prediction in the first tab.")
        return
    history["day_of_week"] = history["day_of_week"].map(dict(enumerate(DAYS)))
    table(history)
    st.download_button("Download as CSV", history.to_csv(index=False).encode("utf-8"),
                       "trafficflow_history.csv", "text/csv")


def analytics_tab(system):
    readings, segments = system.sql.readings(), system.sql.segments()
    readings["congestion"] = readings["level"].map(dict(enumerate(LEVEL_NAMES)))
    by_level = readings.groupby("congestion")
    left, right = st.columns(2)
    with left:
        st.write("**Hours at each congestion level**")
        st.bar_chart(by_level.size().reindex(LEVEL_NAMES, fill_value=0), sort=False,
                     color=BLUE, y_label="Hours")
    with right:
        st.write("**Average speed at each level (km/h)**")
        st.bar_chart(by_level["speed"].mean().reindex(LEVEL_NAMES), sort=False,
                     color=BLUE, y_label="km/h")

    sid = st.selectbox("Road to explore", list(segments), format_func=lambda s: segments[s].name)
    road = readings[readings["segment_id"] == sid]
    left, right = st.columns(2)
    with left:
        st.write("**Volume / capacity, last 7 days**")
        st.line_chart(road.tail(7 * 24).set_index("timestamp")["vc_ratio"], color=BLUE)
    with right:
        st.write("**Speed against traffic volume (darker = more congested)**")
        present = [n for n in LEVEL_NAMES if n in set(road["congestion"])]
        wide = road.pivot(index="timestamp", columns="congestion", values="speed")[present]
        wide["volume"] = road.set_index("timestamp")["volume"]
        st.scatter_chart(wide, x="volume", y=present, x_label="Vehicles per hour",
                         y_label="Speed (km/h)",
                         color=[LEVEL_BLUES[LEVEL_NAMES.index(n)] for n in present])


def queries_tab(system):
    st.subheader("SQL queries")
    name = st.selectbox("Query", list(QUERIES))
    st.code(inspect.cleandoc(QUERIES[name]), language="sql")
    st.write("Result")
    table(system.sql.analyse(name))
    st.subheader("NoSQL query")
    severity = st.slider("Minimum incident severity", 1, 3, 2)
    query = {"severity": {"$gte": severity}}
    docs = system.documents.find("incidents", query)
    st.write(f"`find('incidents', {query})` returned {len(docs)} documents (first 5 shown)")
    st.json([{k: v for k, v in d.items() if k != "_id"} for d in docs[:5]], expanded=1)


def database_tab(system):
    st.subheader("SQL database (SQLite)")
    st.write("Number of rows in each table")
    tables = system.sql.tables()
    for column, (name, rows) in zip(st.columns(len(tables)), tables.items()):
        column.metric(name, f"{rows:,}")
    chosen = st.selectbox("Table", list(tables))
    st.write("Attributes")
    table(system.sql.attributes(chosen))
    st.write("Latest records (up to 100)")
    table(system.sql.records(chosen))

    kind = "JSON files" if isinstance(system.documents, JsonDocumentStore) else "MongoDB"
    st.subheader(f"NoSQL database ({kind})")
    collection = st.selectbox("Collection", COLLECTIONS)
    docs = system.documents.find(collection)
    if not docs:
        st.info("This collection is empty.")
        return
    st.write(f"Fields across {len(docs):,} documents. Not every document has every field.")
    table(pd.DataFrame(describe_fields(docs)))
    st.write("Latest document")
    st.json({**docs[-1], "_id": str(docs[-1]["_id"])})


def model_tab(system):
    run = system.latest_run()
    st.write(f"Model for the all-roads forecast: **{run['best_model']}** "
             f"(trained {run['trained_at'].replace('T', ' ')})")
    results = pd.DataFrame(run["test_results"] + [run["manual_model_result"]])
    table(results.drop(columns="confusion").round(3))
    st.caption("Scores are on the latest 15% of dates, which no model saw in training. The "
               "typed-input model is used by the Predict tab, where past readings are unknown.")
    st.write("**Random forest feature importance**")
    st.bar_chart(pd.Series(run["feature_importance"]), horizontal=True, sort=False, color=BLUE)
    if st.button("Train again"):
        with st.spinner("Training"):
            system.train()
        st.rerun()


def about_tab(system):
    st.markdown("""
**Problem statement.** Design and implement a Python system that stores traffic, weather and
incident data in SQL and NoSQL databases, and uses it to predict whether each road will have Low,
Moderate, High or Severe congestion one hour ahead.

| Objective | Where to see it |
|---|---|
| 1. Model a road network with object-oriented Python | `models.py`: RoadSegment and its three subclasses |
| 2. Store data in SQL and NoSQL databases | Database tab |
| 3. Combine both sources into features | `features.py` |
| 4. Train and compare several models | Model tab |
| 5. Forecast, raise alerts and present results | Predict and All roads tabs |

| Concept | Example in this project |
|---|---|
| Abstraction | `RoadSegment`, `DocumentStore` and `Predictor` are abstract classes |
| Inheritance | `Highway`, `ArterialRoad` and `CityStreet` extend `RoadSegment` |
| Polymorphism | Each road type has its own capacity; each model has its own fit and predict |
| Encapsulation | Private `__lanes` attribute behind a validated property |
| SQL | Keys, joins, a view, a trigger, transactions, window functions |
| NoSQL | Documents with nested and optional fields, queried by operators such as `$gte` |

The literature survey and full concept list are in `docs/TrafficFlow_Report.docx`.
""")


def sidebar(system):
    """Data and database settings. Returns nothing; reruns the page after a change."""
    st.header("Settings")
    st.subheader("Traffic data")
    source = "Imported CSV" if not system.documents.find("weather") else "Simulated"
    st.write(f"Current data: **{source}**")
    upload = st.file_uploader("Use your own CSV", type="csv", help=(
        "Columns: segment_id (S01 to S08), timestamp, volume, speed. "
        "At least 14 days of hourly rows. See sample_traffic_data.csv."))
    if upload and st.button("Replace data and train"):
        with tempfile.TemporaryDirectory() as folder, st.spinner("Importing and training"):
            path = Path(folder) / "upload.csv"
            path.write_bytes(upload.getvalue())
            system.import_csv(path, min_hours=MIN_HOURS_TO_TRAIN)
            system.train()
        clear_results()
        st.rerun()
    if st.button("Reset to simulated data", help="Also clears the prediction history"):
        with st.spinner("Simulating and training"):
            system.simulate()
            system.train()
        clear_results()
        st.rerun()

    st.subheader("MongoDB (optional)")
    if st.session_state.get("mongo_uri"):
        st.success("Connected to MongoDB")
        if st.button("Go back to JSON files"):
            del st.session_state["mongo_uri"]
            st.rerun()
        return
    uri = st.text_input("Connection URI", type="password",
                        placeholder="mongodb://localhost:27017/")
    if st.button("Connect") and uri:
        with TrafficFlowSystem(mongo_uri=uri) as remote:
            copy_collections(system.documents, remote.documents, COLLECTIONS)
        st.session_state["mongo_uri"] = uri
        st.rerun()


def clear_results():
    for key in ("manual", "forecast"):
        st.session_state.pop(key, None)


def guarded(render, system):
    """Show a project error inside its own section and keep the rest of the page working."""
    try:
        render(system)
    except TrafficFlowError as exc:
        st.error(str(exc))


def open_system():
    try:
        return TrafficFlowSystem(mongo_uri=st.session_state.get("mongo_uri"))
    except StorageError as exc:
        if not st.session_state.pop("mongo_uri", None):
            raise
        st.warning(f"{exc}. Using the JSON files instead.")
        return TrafficFlowSystem()


TABS = {"Predict": predict_tab, "All roads": forecast_tab, "History": history_tab,
        "Analytics": analytics_tab, "Queries": queries_tab, "Database": database_tab,
        "Model": model_tab, "About": about_tab}

try:
    with open_system() as system:
        run = system.latest_run()
        if not system.sql.segments() or not run or "manual_model_result" not in run:
            st.info("First-time set-up: create the data and train the models.")
            if st.button("Set up", type="primary"):
                with st.spinner("Simulating and training"):
                    if system.sql.readings().empty:
                        system.simulate()
                    system.train()
                st.rerun()
        else:
            with st.sidebar:
                guarded(sidebar, system)
            for tab, render in zip(st.tabs(list(TABS)), TABS.values()):
                with tab:
                    guarded(render, system)
except TrafficFlowError as exc:
    st.error(str(exc))

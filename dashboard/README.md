# Texas indicator forecasts dashboard

```
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

`data/` holds three tidy CSVs (predictions, metrics, history) built from the model results in
this repo. To rebuild them after re-running the models: `python dashboard/prepare_data.py`.

import pandas as pd

storms = pd.read_csv("../Data/papacharalampous-storm-typology/storm_metadata.csv")

print(storms["timestamp_start_UTC"].max())

import pandas as pd
from simulator import Simulator

df = pd.read_csv("data/raw/Train.csv")
df["Date"] = pd.to_datetime(df["Date"])

sim = Simulator("config.yaml")
results = sim.replay("2024-01-01", "2024-03-31", df)
print(results.head())
print(sim.feedback_summary(results))

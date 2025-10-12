import json
import math
import random
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score, f1_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Data cargada
with open("kb_example.json", "r", encoding="utf-8") as f:
    kb = json.load(f)


stations = {k: (v[0], (v[1], v[2])) for k, v in kb["stations"].items()}
lines = [(l[0], l[1], l[2], l[3]) for l in kb["lines"]]  # ← ESTA VARIABLE REEMPLAZA “routes”
transfers = [(t[0], t[1], t[2], t[3]) for t in kb["transfers"]]

# Función para calcular distancia euclidiana entre estaciones calcular la distancia en kilómetros entre dos estaciones, usando sus coordenadas geográficas.
def euclidean(stationA, stationB):
    (x1, y1) = stations[stationA][1]
    (x2, y2) = stations[stationB][1]
    return math.hypot(x2 - x1, y2 - y1)

# Crear dataset sintético 
data = []
station_keys = list(stations.keys())

for _ in range(1000):
    o, d = random.sample(station_keys, 2)
    line = random.choice(["L1", "L2", "L3"])
    distance = euclidean(o, d)
    hour = random.randint(5, 23)
    num_passengers = random.randint(20, 200)
    congestion_factor = random.uniform(0.9, 1.6)
    base_time = distance * 5  # minutos por km
    travel_time = base_time * congestion_factor
    congested = 1 if travel_time > base_time * 1.25 else 0

    data.append({
        "origin": o,
        "destination": d,
        "line": line,
        "distance_km": distance,
        "hour": hour,
        "num_passengers": num_passengers,
        "travel_time_minutes": round(travel_time, 2),
        "congested": congested
    })

df = pd.DataFrame(data)
print('df', df)
os.makedirs("data", exist_ok=True)
df.to_csv("data/transit_dataset.csv", index=False)
print("✅ Dataset generado:", df.shape)

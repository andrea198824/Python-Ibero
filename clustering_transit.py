import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def load_data(path="data/transit_dataset.csv"):
    """Carga los datos del archivo CSV."""
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    """Preprocesa los datos: convierte categóricas, escala numéricas."""
    df = df.copy()

    # Convertimos las columnas categóricas a numéricas (One-Hot Encoding)
    df_encoded = pd.get_dummies(df, columns=["origin", "destination", "line"], drop_first=True)

    # Escalamos las variables numéricas
    numeric_cols = ["distance_km", "hour", "num_passengers", "travel_time_minutes", "congested"]
    scaler = StandardScaler()
    df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])

    return df_encoded


def apply_kmeans(df_encoded, n_clusters=3):
    """Aplica el algoritmo K-Means y devuelve el dataframe con etiquetas."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df_encoded["cluster"] = kmeans.fit_predict(df_encoded)
    return df_encoded, kmeans


if __name__ == "__main__":
    df = load_data()
    df_prep = preprocess_data(df)
    df_clustered, model = apply_kmeans(df_prep)

    print(df_clustered.head())

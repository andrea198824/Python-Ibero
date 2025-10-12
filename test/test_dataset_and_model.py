
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from clustering_transit import load_data, preprocess_data, apply_kmeans


def test_data_exists():
    df = load_data()
    assert not df.empty, "El dataset está vacío."


def test_columns_and_no_nulls():
    df = load_data()
    expected_cols = [
        "origin",
        "destination",
        "line",
        "distance_km",
        "hour",
        "num_passengers",
        "travel_time_minutes",
        "congested"
    ]
    assert all(col in df.columns for col in expected_cols), "Faltan columnas esperadas."
    assert not df.isnull().values.any(), "El dataset contiene valores nulos."


def test_preprocess_and_kmeans():
    df = load_data()
    df_prep = preprocess_data(df)
    df_clustered, model = apply_kmeans(df_prep)

    assert "cluster" in df_clustered.columns, "No se creó la columna 'cluster'."
    assert df_clustered["cluster"].nunique() <= 3, "Número incorrecto de clusters."

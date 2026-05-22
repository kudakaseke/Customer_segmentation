import io
from typing import List

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_file
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)


def get_numeric_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include=["number"]).columns.tolist()


@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "error": None,
        "result_ready": False,
        "numeric_columns": [],
        "selected_columns": [],
        "n_clusters": 4,
        "silhouette": None,
        "cluster_counts": {},
        "preview": [],
        "columns": [],
    }

    if request.method == "POST":
        file = request.files.get("dataset")
        if not file or file.filename == "":
            context["error"] = "Please upload a CSV file."
            return render_template("index.html", **context)

        try:
            df = pd.read_csv(file)
        except Exception:
            context["error"] = "Invalid CSV. Please upload a valid CSV file."
            return render_template("index.html", **context)

        if df.empty:
            context["error"] = "The uploaded CSV is empty."
            return render_template("index.html", **context)

        numeric_columns = get_numeric_columns(df)
        context["numeric_columns"] = numeric_columns

        if len(numeric_columns) < 2:
            context["error"] = "Need at least 2 numeric columns for segmentation."
            return render_template("index.html", **context)

        selected_columns = request.form.getlist("features")
        if not selected_columns:
            selected_columns = numeric_columns[: min(4, len(numeric_columns))]

        selected_columns = [c for c in selected_columns if c in numeric_columns]
        if len(selected_columns) < 2:
            context["error"] = "Please select at least 2 numeric features."
            return render_template("index.html", **context)

        try:
            n_clusters = int(request.form.get("n_clusters", "4"))
        except ValueError:
            n_clusters = 4

        n_clusters = max(2, min(n_clusters, 10))

        model_df = df[selected_columns].copy()
        model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna()

        if len(model_df) < n_clusters:
            context["error"] = (
                "Not enough valid rows after cleaning missing values for the selected clusters."
            )
            return render_template("index.html", **context)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(model_df)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        silhouette = float(silhouette_score(X_scaled, labels)) if len(model_df) > n_clusters else None

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)

        result_df = model_df.copy()
        result_df["segment"] = labels
        result_df["pca_x"] = coords[:, 0]
        result_df["pca_y"] = coords[:, 1]

        # Keep segmented CSV in memory for this response cycle.
        csv_bytes = result_df.to_csv(index=False).encode("utf-8")

        context.update(
            {
                "result_ready": True,
                "selected_columns": selected_columns,
                "n_clusters": n_clusters,
                "silhouette": None if silhouette is None else round(silhouette, 4),
                "cluster_counts": result_df["segment"].value_counts().sort_index().to_dict(),
                "preview": result_df.head(20).to_dict(orient="records"),
                "columns": result_df.columns.tolist(),
                "download_token": csv_bytes.hex(),
            }
        )

    return render_template("index.html", **context)


@app.route("/download", methods=["POST"])
def download():
    token = request.form.get("download_token", "")
    if not token:
        return "No data available for download.", 400

    try:
        data = bytes.fromhex(token)
    except ValueError:
        return "Corrupted download token.", 400

    return send_file(
        io.BytesIO(data),
        mimetype="text/csv",
        as_attachment=True,
        download_name="segmented_customers.csv",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5513, debug=True)

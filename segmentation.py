import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import joblib

st.title("📊 Customer Segmentation with KMeans & DBSCAN")

# --- File Upload ---
uploaded_file = st.file_uploader("Upload your CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### Data Preview")
    st.dataframe(df.head())

    # --- Drop CustomerID if exists ---
    if "CustomerID" in df.columns:
        df.drop("CustomerID", axis=1, inplace=True)

    # --- Column selection ---
    st.write("### Select Features for Clustering")
    feature_cols = st.multiselect(
        "Choose features",
        options=df.columns.tolist(),
        default=['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    )

    if len(feature_cols) < 2:
        st.warning("Please select at least 2 features for clustering.")
    else:
        X = df[feature_cols]

        # --- Scale data ---
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # --- Choose algorithm ---
        algorithm = st.selectbox("Choose Clustering Algorithm", ["KMeans", "DBSCAN"])

        if algorithm == "KMeans":
            k = st.slider("Number of clusters (K)", 2, 10, 6)
            kmeans = KMeans(n_clusters=k, random_state=42)
            df['Cluster'] = kmeans.fit_predict(X_scaled)

            # --- Silhouette Score ---
            score = silhouette_score(X_scaled, df['Cluster'])
            st.write(f"**KMeans Silhouette Score:** {score:.3f}")

            # --- Save model ---
            if st.button("Save KMeans Model"):
                joblib.dump(kmeans, "kmeans_model.pkl")
                joblib.dump(scaler, "scaler.pkl")
                st.success("✅ KMeans model saved!")

        elif algorithm == "DBSCAN":
            eps = st.slider("Epsilon (eps)", 0.1, 5.0, 0.5, 0.1)
            min_samples = st.slider("Min Samples", 2, 20, 6)
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            df['Cluster'] = dbscan.fit_predict(X_scaled)

            # --- Silhouette Score ---
            valid_clusters = df[df['Cluster'] != -1]
            if len(valid_clusters['Cluster'].unique()) > 1:
                score = silhouette_score(valid_clusters[feature_cols], valid_clusters['Cluster'])
                st.write(f"**DBSCAN Silhouette Score:** {score:.3f}")
            else:
                st.warning("Not enough valid clusters for silhouette score.")

            # --- Save model ---
            if st.button("Save DBSCAN Model"):
                joblib.dump(dbscan, "dbscan_model.pkl")
                joblib.dump(scaler, "scaler.pkl")
                st.success("✅ DBSCAN model saved!")

        # --- Cluster Summary ---
        st.write("### Cluster Summary")
        cluster_summary = df.groupby("Cluster")[feature_cols].mean()
        st.dataframe(cluster_summary)

        # --- Visualization: PCA 2D ---
        st.write("### PCA Visualization")
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        df['pca1'], df['pca2'] = X_pca[:,0], X_pca[:,1]

        fig, ax = plt.subplots(figsize=(8,6))
        scatter = ax.scatter(df['pca1'], df['pca2'], c=df['Cluster'], cmap='Set1', s=60)
        plt.xlabel("PCA 1")
        plt.ylabel("PCA 2")
        plt.title(f"{algorithm} Clusters (PCA Projection)")
        plt.colorbar(scatter, label="Cluster")
        st.pyplot(fig)

else:
    st.info("👆 Upload a dataset to begin clustering.")

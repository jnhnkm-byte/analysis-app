import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
from scipy.cluster.hierarchy import dendrogram, linkage
import io

st.title("🎯 군집분석")

SAMPLE = pd.DataFrame({
    "매출액": [120,350,130,380,140,360,125,370,145,355,500,520,510,490,530],
    "고객수": [50,30,55,28,48,32,52,29,47,31,80,85,82,78,88],
    "광고비": [20,40,22,42,18,38,21,41,19,39,60,62,58,65,61],
})

opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
if opt == "샘플": df = SAMPLE.copy()
else:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else: st.stop()
st.dataframe(df, use_container_width=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
selected = st.multiselect("분석 변수", num_cols, default=num_cols)
if len(selected) < 2: st.warning("2개 이상 선택"); st.stop()

method = st.selectbox("군집 방법", ["K-Means", "계층적 군집분석"])
n_clusters = st.slider("군집 수", 2, 10, 3)

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    X = df[selected].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if method == "K-Means":
        # 엘보우
        st.markdown("### 📉 엘보우 분석")
        inertias = []
        sil_scores = []
        K_range = range(2, min(11, len(X)))
        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
            inertias.append(km.inertia_)
            sil_scores.append(silhouette_score(X_scaled, km.labels_))
        fig, (ax1,ax2) = plt.subplots(1,2,figsize=(12,4))
        ax1.plot(K_range, inertias, 'bo-'); ax1.set_xlabel("k"); ax1.set_ylabel("Inertia"); ax1.set_title("Elbow Method")
        ax2.plot(K_range, sil_scores, 'ro-'); ax2.set_xlabel("k"); ax2.set_ylabel("Silhouette"); ax2.set_title("Silhouette Score")
        plt.tight_layout(); st.pyplot(fig)

        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(X_scaled)
        labels = km.labels_
    else:
        st.markdown("### 🌳 덴드로그램")
        Z = linkage(X_scaled, method='ward')
        fig, ax = plt.subplots(figsize=(12,5))
        dendrogram(Z, ax=ax, truncate_mode='lastp', p=30)
        ax.set_title("Dendrogram (Ward)"); ax.set_xlabel("Sample"); ax.set_ylabel("Distance")
        st.pyplot(fig)

        hc = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward').fit(X_scaled)
        labels = hc.labels_

    df_result = X.copy()
    df_result["군집"] = labels + 1
    sil = silhouette_score(X_scaled, labels)

    st.markdown("### 📊 군집별 기술통계")
    cluster_stats = df_result.groupby("군집")[selected].agg(["mean","std","count"])
    st.dataframe(cluster_stats.round(3), use_container_width=True)

    st.metric("실루엣 점수", f"{sil:.3f}", help=">0.5 좋음, >0.25 적정")

    # 산점도 (2변수)
    if len(selected) >= 2:
        st.markdown("### 🗺️ 군집 시각화")
        fig, ax = plt.subplots(figsize=(8,6))
        scatter = ax.scatter(X_scaled[:,0], X_scaled[:,1], c=labels, cmap='Set1', s=100, edgecolors='white')
        ax.set_xlabel(selected[0]); ax.set_ylabel(selected[1])
        ax.set_title("Cluster Visualization"); plt.colorbar(scatter, ax=ax, label="Cluster")
        st.pyplot(fig)

    # 군집 크기
    sizes = df_result["군집"].value_counts().sort_index()
    size_text = ", ".join([f"군집 {k}: {v}개" for k,v in sizes.items()])

    report = f"""[분석 방법]
본 연구에서는 {', '.join(selected)}를 기준으로 {method}을 실시하여 {n_clusters}개 군집으로 분류하였다. 분석 전 변수를 표준화하였다.

[분석 결과]
{n_clusters}개 군집이 도출되었으며, 각 군집의 크기는 {size_text}이었다.
실루엣 점수는 {sil:.3f}으로 {'양호한' if sil > 0.5 else '적정 수준의' if sil > 0.25 else '다소 낮은'} 군집 분리도를 보였다."""

    for c in sorted(df_result["군집"].unique()):
        cluster_data = df_result[df_result["군집"]==c][selected]
        means = ", ".join([f"{col}={cluster_data[col].mean():.2f}" for col in selected])
        report += f"\n군집 {c}(n={len(cluster_data)}): {means}"

    st.text_area("📝 논문용 리포트:", report, height=250)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        df_result.to_excel(w, sheet_name="군집결과", index=False)
    st.download_button("📥 다운로드", buf.getvalue(), "군집분석_결과.xlsx")

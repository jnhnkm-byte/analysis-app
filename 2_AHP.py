import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
from sklearn.decomposition import PCA
from scipy import stats as sp_stats
import io

st.title("🧩 요인분석 (PCA)")

SAMPLE = pd.DataFrame({
    "리더십": [4,5,3,4,5,3,4,5,2,4,5,3,4,5,3,4,5,2,3,4],
    "소통능력": [3,5,3,4,4,3,4,5,2,4,5,3,3,4,3,4,5,2,3,4],
    "전문성": [5,4,4,5,3,4,5,4,3,5,4,4,5,4,4,5,4,3,4,5],
    "분석력": [4,4,5,5,3,4,4,4,3,5,4,5,4,4,5,5,3,3,4,4],
    "창의성": [3,3,4,3,5,3,3,4,4,3,3,4,3,3,4,3,5,4,3,3],
    "혁신성": [3,4,4,3,5,3,3,4,4,3,4,4,3,4,4,3,5,4,3,3],
    "협업": [4,5,3,4,4,3,5,5,2,4,5,3,4,5,3,4,4,2,3,4],
    "책임감": [5,4,4,5,4,4,5,4,3,5,4,4,5,4,4,5,4,3,4,5],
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
if len(selected) < 2: st.warning("2개 이상 선택해 주세요."); st.stop()

n_components = st.slider("요인 수", 1, min(len(selected), 10), min(3, len(selected)))

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    X = df[selected].dropna()
    # 표준화
    X_std = (X - X.mean()) / X.std()
    corr_matrix = X_std.corr()

    # KMO 계산 (manual)
    corr = corr_matrix.values
    inv_corr = np.linalg.pinv(corr)
    partial = np.zeros_like(corr)
    n = corr.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j:
                partial[i,j] = -inv_corr[i,j] / np.sqrt(inv_corr[i,i]*inv_corr[j,j])
    r2_sum = np.sum(corr**2) - n
    p2_sum = np.sum(partial**2) - n
    kmo = r2_sum / (r2_sum + p2_sum)

    # Bartlett
    n_obs = len(X)
    chi2 = -(n_obs - 1 - (2*len(selected)+5)/6) * np.log(np.linalg.det(corr))
    dof = len(selected)*(len(selected)-1)/2
    bart_p = sp_stats.chi2.sf(chi2, dof)

    st.markdown("### ✅ 적합성 검정")
    c1, c2 = st.columns(2)
    c1.metric("KMO", f"{kmo:.3f}", help="0.6 이상이면 적합")
    c2.metric("Bartlett p-value", f"{bart_p:.4f}", help="0.05 미만이면 적합")

    if kmo < 0.5:
        st.warning("KMO가 0.5 미만으로 요인분석에 부적합할 수 있습니다.")

    # PCA
    pca = PCA(n_components=n_components)
    pca.fit(X_std)

    # 스크리 플롯
    st.markdown("### 📉 스크리 플롯")
    pca_full = PCA().fit(X_std)
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(range(1, len(pca_full.explained_variance_ratio_)+1),
            pca_full.explained_variance_ratio_, 'bo-')
    ax.axhline(y=1/len(selected), color='r', linestyle='--', label='Average')
    ax.set_xlabel("Component"); ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("Scree Plot"); ax.legend()
    st.pyplot(fig)

    # 고유값
    st.markdown("### 📊 고유값 및 분산 설명력")
    eigen_df = pd.DataFrame({
        "요인": [f"Factor {i+1}" for i in range(len(pca_full.explained_variance_))],
        "고유값": pca_full.explained_variance_.round(3),
        "분산비율(%)": (pca_full.explained_variance_ratio_*100).round(2),
        "누적비율(%)": (np.cumsum(pca_full.explained_variance_ratio_)*100).round(2),
    })
    st.dataframe(eigen_df, use_container_width=True)

    # Varimax 회전
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

    def varimax(Phi, gamma=1.0, q=20, tol=1e-6):
        p, k = Phi.shape
        R = np.eye(k)
        d = 0
        for _ in range(q):
            Lambda = Phi @ R
            u, s, vt = np.linalg.svd(
                Phi.T @ (Lambda**3 - (gamma/p) * Lambda @ np.diag(np.sum(Lambda**2, axis=0))))
            R = u @ vt
            d_new = np.sum(s)
            if abs(d_new - d) < tol: break
            d = d_new
        return Phi @ R

    rotated = varimax(loadings)

    st.markdown("### 📋 요인 적재량 (Varimax 회전 후)")
    loading_df = pd.DataFrame(rotated,
                              index=selected,
                              columns=[f"Factor {i+1}" for i in range(n_components)])
    loading_df["공통성"] = (rotated**2).sum(axis=1)
    loading_df = loading_df.round(3)

    # 하이라이트
    styled = loading_df.style.apply(
        lambda x: ['font-weight: bold' if abs(v) > 0.5 and c != '공통성' else '' for c, v in zip(loading_df.columns, x)], axis=1)
    st.dataframe(styled, use_container_width=True)
    st.caption("굵은 글씨: 적재량 절대값 > 0.5")

    total_var = sum(pca.explained_variance_ratio_) * 100

    report = f"""[분석 방법]
본 연구에서는 {len(selected)}개 변수의 차원 축소를 위해 주성분분석(PCA)을 실시하고 Varimax 회전을 적용하였다.

[적합성 검정]
KMO 표본적합성 검정 결과 KMO={kmo:.3f}으로 {'적합한' if kmo >= 0.6 else '다소 낮은'} 수준이었다.
Bartlett 구형성 검정 결과 χ²={chi2:.3f}(df={int(dof)}, p={bart_p:.4f})로 {'유의하여 요인분석에 적합하였다' if bart_p < 0.05 else '유의하지 않았다'}.

[분석 결과]
{n_components}개 요인이 추출되었으며, 총 분산의 {total_var:.1f}%를 설명하였다."""

    for i in range(n_components):
        high_vars = loading_df.index[abs(rotated[:, i]) > 0.5].tolist()
        if high_vars:
            report += f"\n요인 {i+1}: {', '.join(high_vars)} (적재량 > 0.5)"

    st.text_area("📝 논문용 리포트:", report, height=300)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        loading_df.to_excel(w, sheet_name="요인적재량")
        eigen_df.to_excel(w, sheet_name="고유값", index=False)
    st.download_button("📥 다운로드", buf.getvalue(), "요인분석_결과.xlsx")

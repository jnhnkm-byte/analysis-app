import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score
import io

st.title("🎯 판별분석 (LDA)")

np.random.seed(42)
n = 30
SAMPLE = pd.DataFrame({
    "그룹": ["성공"]*n + ["실패"]*n,
    "매출성장률": np.concatenate([np.random.normal(15, 5, n), np.random.normal(5, 5, n)]).round(1),
    "R&D투자비율": np.concatenate([np.random.normal(12, 3, n), np.random.normal(6, 3, n)]).round(1),
    "직원만족도": np.concatenate([np.random.normal(4.0, 0.5, n), np.random.normal(3.0, 0.5, n)]).round(2),
})

opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
if opt == "샘플": df = SAMPLE.copy()
else:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else: st.stop()
st.dataframe(df.head(20), use_container_width=True)

group_col = st.selectbox("그룹 변수", df.columns, index=0)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
pred_cols = st.multiselect("예측 변수", num_cols, default=num_cols)
if not pred_cols: st.stop()

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    X = df[pred_cols].values
    y = df[group_col].values
    
    lda = LinearDiscriminantAnalysis()
    lda.fit(X, y)
    y_pred = lda.predict(X)
    
    acc = accuracy_score(y, y_pred)
    cv_scores = cross_val_score(lda, X, y, cv=min(5, len(df)//2))

    st.markdown("### 📊 분류 결과")
    c1, c2 = st.columns(2)
    c1.metric("분류 정확도", f"{acc*100:.1f}%")
    c2.metric("교차검증 정확도", f"{cv_scores.mean()*100:.1f}% (±{cv_scores.std()*100:.1f}%)")

    # 혼동행렬
    st.markdown("### 📋 혼동행렬")
    cm = confusion_matrix(y, y_pred)
    labels = sorted(df[group_col].unique())
    cm_df = pd.DataFrame(cm, index=[f"실제:{l}" for l in labels], columns=[f"예측:{l}" for l in labels])
    st.dataframe(cm_df, use_container_width=True)

    # 분류 보고서
    st.markdown("### 📋 분류 보고서")
    st.text(classification_report(y, y_pred))

    # 판별함수 계수
    st.markdown("### 📐 판별함수 계수")
    coef_df = pd.DataFrame({
        "변수": pred_cols,
        "계수": lda.coef_[0].round(4) if len(lda.classes_) == 2 else lda.coef_[0].round(4),
    })
    st.dataframe(coef_df, use_container_width=True)

    # 시각화 (2클래스, LDA 1차원)
    if len(labels) == 2:
        st.markdown("### 📉 판별함수 분포")
        X_lda = lda.transform(X)
        fig, ax = plt.subplots(figsize=(10, 4))
        for label in labels:
            mask = y == label
            ax.hist(X_lda[mask], bins=15, alpha=0.6, label=str(label))
        ax.set_xlabel("Discriminant Function"); ax.set_ylabel("Frequency")
        ax.set_title("LDA Distribution"); ax.legend()
        st.pyplot(fig)

    # 그룹별 평균
    st.markdown("### 📋 그룹별 평균")
    group_means = df.groupby(group_col)[pred_cols].mean().round(3)
    st.dataframe(group_means, use_container_width=True)

    coef_text = ", ".join([f"{row['변수']}({row['계수']:.3f})" for _, row in coef_df.iterrows()])
    report = f"""[분석 방법]
{group_col}을 기준으로 {', '.join(pred_cols)}을 예측변수로 하는 선형판별분석(LDA)을 실시하였다.

[분석 결과]
판별분석의 분류 정확도는 {acc*100:.1f}%였으며, 5-fold 교차검증 정확도는 {cv_scores.mean()*100:.1f}%(±{cv_scores.std()*100:.1f}%)로 나타났다.
판별함수 계수는 {coef_text}이었다."""

    for label in labels:
        means = ", ".join([f"{c}={group_means.loc[label, c]:.3f}" for c in pred_cols])
        report += f"\n{label} 그룹 평균: {means}"

    st.text_area("📝 논문용 리포트:", report, height=250)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        cm_df.to_excel(w, sheet_name="혼동행렬")
        coef_df.to_excel(w, sheet_name="판별계수", index=False)
        group_means.to_excel(w, sheet_name="그룹평균")
    st.download_button("📥 다운로드", buf.getvalue(), "판별분석_결과.xlsx")

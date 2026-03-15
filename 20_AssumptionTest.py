import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import seaborn as sns
import io
from scipy import stats as sp_stats

st.title("📋 기술통계 & 상관분석")

# 샘플
SAMPLE = pd.DataFrame({
    "매출액": [120, 150, 130, 170, 160, 140, 180, 155, 145, 165],
    "광고비": [20, 25, 22, 30, 28, 24, 35, 27, 23, 29],
    "직원수": [10, 12, 11, 15, 14, 12, 18, 13, 11, 14],
    "만족도": [3.5, 4.0, 3.8, 4.5, 4.2, 3.9, 4.7, 4.1, 3.7, 4.3],
})

st.markdown("### 1️⃣ 데이터 준비")
opt = st.radio("데이터 선택", ["샘플 데이터", "파일 업로드"], horizontal=True)
if opt == "샘플 데이터":
    df = SAMPLE.copy()
else:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f:
        df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else:
        st.warning("파일을 업로드해 주세요."); st.stop()

st.dataframe(df, use_container_width=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
selected = st.multiselect("분석 변수 선택", num_cols, default=num_cols)
if not selected:
    st.warning("변수를 1개 이상 선택해 주세요."); st.stop()

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    sub = df[selected]

    # 기술통계
    st.markdown("### 📊 기술통계량")
    desc = sub.describe().T
    desc["왜도"] = sub.skew()
    desc["첨도"] = sub.kurtosis()
    desc = desc.round(4)
    st.dataframe(desc, use_container_width=True)

    # 상관분석
    st.markdown("### 🔗 상관분석")
    method = st.selectbox("상관계수", ["Pearson", "Spearman"])
    corr = sub.corr(method=method.lower())

    st.dataframe(corr.round(4), use_container_width=True)

    # 히트맵
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title(f"{method} Correlation Matrix")
    st.pyplot(fig)

    # p-value 행렬
    st.markdown("### 📐 상관계수 유의확률 (p-value)")
    n = len(sub)
    p_matrix = pd.DataFrame(np.zeros((len(selected), len(selected))),
                            index=selected, columns=selected)
    for i, c1 in enumerate(selected):
        for j, c2 in enumerate(selected):
            if i == j:
                p_matrix.iloc[i,j] = 0
            else:
                if method == "Pearson":
                    _, p = sp_stats.pearsonr(sub[c1].dropna(), sub[c2].dropna())
                else:
                    _, p = sp_stats.spearmanr(sub[c1].dropna(), sub[c2].dropna())
                p_matrix.iloc[i,j] = round(p, 4)
    st.dataframe(p_matrix, use_container_width=True)

    # 리포트
    st.markdown("### 📝 논문용 리포트")
    lines = ["[분석 방법]",
             f"본 연구에서는 주요 변수들의 기술통계량을 산출하고, {method} 상관분석을 실시하였다.",
             "", "[분석 결과]",
             f"분석 대상 표본 수는 {n}개이며, 각 변수의 기술통계량은 다음과 같다.", ""]
    for col in selected:
        lines.append(f"  {col}: M={desc.loc[col,'mean']:.3f}, SD={desc.loc[col,'std']:.3f}, "
                     f"왜도={desc.loc[col,'왜도']:.3f}, 첨도={desc.loc[col,'첨도']:.3f}")
    lines += ["", "상관분석 결과, 주요 변수 간 상관관계는 다음과 같이 나타났다.", ""]
    for i, c1 in enumerate(selected):
        for j, c2 in enumerate(selected):
            if j > i:
                r = corr.iloc[i,j]
                p = p_matrix.iloc[i,j]
                sig = "유의하였다(p<.05)" if p < 0.05 else "유의하지 않았다(p≥.05)"
                lines.append(f"  {c1}와(과) {c2}: r={r:.3f}, p={p:.3f}으로 {sig}")
    report = "\n".join(lines)
    st.text_area("복사하여 논문에 활용하세요:", report, height=300)

    # 다운로드
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        desc.to_excel(w, sheet_name="기술통계")
        corr.to_excel(w, sheet_name="상관행렬")
        p_matrix.to_excel(w, sheet_name="p-value")
    st.download_button("📥 결과 다운로드", buf.getvalue(), "기술통계_상관분석.xlsx")

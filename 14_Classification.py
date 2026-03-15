import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats as sp
import io

st.title("🔢 카이제곱 검정")

SAMPLE = pd.DataFrame({
    "성별": ["남","남","남","남","남","여","여","여","여","여"]*5,
    "선호제품": ["A","A","B","C","B","A","C","C","B","C"]*5,
})

analysis = st.selectbox("분석 유형", ["독립성 검정", "적합도 검정"])

if analysis == "독립성 검정":
    opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
    if opt == "샘플": df = SAMPLE.copy()
    else:
        f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
        if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
        else: st.stop()
    st.dataframe(df.head(20), use_container_width=True)

    row_var = st.selectbox("행 변수", df.columns, index=0)
    col_var = st.selectbox("열 변수", [c for c in df.columns if c != row_var])

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        ct = pd.crosstab(df[row_var], df[col_var])
        st.markdown("### 📋 교차표 (관측빈도)")
        st.dataframe(ct, use_container_width=True)

        chi2, p, dof, expected = sp.chi2_contingency(ct)
        st.markdown("### 📋 기대빈도")
        exp_df = pd.DataFrame(expected, index=ct.index, columns=ct.columns).round(2)
        st.dataframe(exp_df, use_container_width=True)

        # Cramer's V
        n = ct.values.sum()
        k = min(ct.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * k)) if k > 0 else 0

        st.markdown("### 📊 검정 결과")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("χ²", f"{chi2:.3f}")
        c2.metric("df", str(dof))
        c3.metric("p-value", f"{p:.4f}")
        c4.metric("Cramer's V", f"{cramers_v:.3f}")

        sig = "유의한 관련성이 있는 것으로 나타났다(p<.05)" if p < 0.05 else "유의한 관련성이 없는 것으로 나타났다(p≥.05)"
        report = f"""[분석 방법]
{row_var}과(와) {col_var} 간의 관련성을 검증하기 위해 카이제곱 독립성 검정을 실시하였다.

[분석 결과]
카이제곱 검정 결과, χ²={chi2:.3f}(df={dof}, p={p:.4f})로 두 변수 간 {sig}
효과크기는 Cramer's V={cramers_v:.3f}이었다."""
        st.text_area("📝 논문용 리포트:", report, height=200)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
            ct.to_excel(w, sheet_name="교차표")
            exp_df.to_excel(w, sheet_name="기대빈도")
        st.download_button("📥 다운로드", buf.getvalue(), "카이제곱_결과.xlsx")

else:  # 적합도
    st.markdown("관측빈도와 기대비율을 입력하세요.")
    n_cat = st.number_input("범주 수", 2, 20, 4)
    obs = []
    exp_ratio = []
    cols = st.columns(n_cat)
    for i in range(n_cat):
        with cols[i % len(cols)]:
            o = st.number_input(f"범주{i+1} 관측", min_value=0, value=25+i*5, key=f"obs_{i}")
            e = st.number_input(f"범주{i+1} 기대비율", min_value=0.01, value=1.0/n_cat, key=f"exp_{i}")
            obs.append(o); exp_ratio.append(e)

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        obs = np.array(obs)
        exp_ratio = np.array(exp_ratio)
        exp_freq = exp_ratio / exp_ratio.sum() * obs.sum()
        chi2, p = sp.chisquare(obs, f_exp=exp_freq)

        st.markdown("### 📊 결과")
        res_df = pd.DataFrame({"범주": [f"범주{i+1}" for i in range(n_cat)],
                               "관측빈도": obs, "기대빈도": exp_freq.round(2)})
        st.dataframe(res_df, use_container_width=True)
        st.markdown(f"**χ²={chi2:.3f}, df={n_cat-1}, p={p:.4f}**")

        report = f"""[분석 방법]
관측빈도와 기대빈도의 일치 여부를 검증하기 위해 카이제곱 적합도 검정을 실시하였다.

[분석 결과]
검정 결과 χ²={chi2:.3f}(df={n_cat-1}, p={p:.4f})로 {'관측빈도와 기대빈도 간 유의한 차이가 있었다' if p < 0.05 else '유의한 차이가 없었다'}."""
        st.text_area("📝 논문용 리포트:", report, height=150)

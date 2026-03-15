import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats as sp
import io

st.title("📏 t-검정 & 분산분석 (ANOVA)")

SAMPLE_IND = pd.DataFrame({
    "그룹": ["A"]*10 + ["B"]*10,
    "점수": [78,82,85,79,88,84,90,76,83,87, 72,68,75,70,74,69,73,71,76,67]
})
SAMPLE_PAIRED = pd.DataFrame({
    "사전": [65,70,72,68,74,69,71,73,67,76],
    "사후": [78,82,80,75,85,79,83,81,74,88]
})
SAMPLE_ANOVA = pd.DataFrame({
    "그룹": ["A"]*8 + ["B"]*8 + ["C"]*8,
    "성과": [85,88,82,90,87,84,86,89, 78,75,80,72,76,74,77,79, 92,95,88,97,93,90,94,91]
})

analysis = st.selectbox("분석 유형", ["독립표본 t-검정", "대응표본 t-검정", "일원배치 ANOVA"])

if analysis == "독립표본 t-검정":
    st.markdown("### 1️⃣ 데이터")
    opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
    if opt == "샘플":
        df = SAMPLE_IND.copy()
    else:
        f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
        if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
        else: st.warning("파일 업로드 필요"); st.stop()
    st.dataframe(df, use_container_width=True)

    group_col = st.selectbox("그룹 변수", df.columns)
    value_col = st.selectbox("측정 변수", [c for c in df.columns if c != group_col])

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        groups = df[group_col].unique()
        if len(groups) != 2:
            st.error("그룹이 정확히 2개여야 합니다."); st.stop()
        g1 = df[df[group_col]==groups[0]][value_col].dropna()
        g2 = df[df[group_col]==groups[1]][value_col].dropna()

        # Levene
        lev_stat, lev_p = sp.levene(g1, g2)
        equal_var = lev_p >= 0.05

        # t-test
        t_stat, t_p = sp.ttest_ind(g1, g2, equal_var=equal_var)
        cohens_d = (g1.mean()-g2.mean()) / np.sqrt((g1.var()+g2.var())/2)

        st.markdown("### 📊 결과")
        col1, col2 = st.columns(2)
        col1.markdown(f"**{groups[0]}**: M={g1.mean():.3f}, SD={g1.std():.3f}, n={len(g1)}")
        col2.markdown(f"**{groups[1]}**: M={g2.mean():.3f}, SD={g2.std():.3f}, n={len(g2)}")

        st.markdown(f"**Levene 등분산 검정**: F={lev_stat:.3f}, p={lev_p:.4f} → {'등분산 가정 충족' if equal_var else '등분산 가정 위반 (Welch t-test 적용)'}")
        st.markdown(f"**t-검정 결과**: t={t_stat:.3f}, p={t_p:.4f}, Cohen's d={cohens_d:.3f}")

        sig = "유의한 차이가 있는 것으로 나타났다(p<.05)" if t_p < 0.05 else "유의한 차이가 없는 것으로 나타났다(p≥.05)"

        report = f"""[분석 방법]
두 집단 간 {value_col}의 차이를 검증하기 위해 독립표본 t-검정을 실시하였다. 등분산 검정은 Levene 검정을 사용하였다.

[분석 결과]
{groups[0]} 집단(M={g1.mean():.3f}, SD={g1.std():.3f})과 {groups[1]} 집단(M={g2.mean():.3f}, SD={g2.std():.3f})의 {value_col}에 대해 독립표본 t-검정을 실시한 결과, t={t_stat:.3f}, p={t_p:.4f}로 두 집단 간 {sig}
효과크기는 Cohen's d={cohens_d:.3f}으로 나타났다."""
        st.text_area("📝 논문용 리포트:", report, height=200)

        buf = io.BytesIO()
        result = pd.DataFrame({"항목":["t","p","Cohen's d","Levene F","Levene p"],
                               "값":[t_stat,t_p,cohens_d,lev_stat,lev_p]})
        result.to_excel(buf, index=False, engine="xlsxwriter")
        st.download_button("📥 다운로드", buf.getvalue(), "t검정_결과.xlsx")

elif analysis == "대응표본 t-검정":
    st.markdown("### 1️⃣ 데이터")
    opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
    if opt == "샘플":
        df = SAMPLE_PAIRED.copy()
    else:
        f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
        if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
        else: st.warning("파일 업로드 필요"); st.stop()
    st.dataframe(df, use_container_width=True)

    col1_name = st.selectbox("사전(Before) 변수", df.columns, index=0)
    col2_name = st.selectbox("사후(After) 변수", [c for c in df.columns if c != col1_name])

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        v1, v2 = df[col1_name].dropna(), df[col2_name].dropna()
        t_stat, t_p = sp.ttest_rel(v1, v2)
        diff = v2 - v1
        cohens_d = diff.mean() / diff.std()

        st.markdown("### 📊 결과")
        st.markdown(f"**{col1_name}**: M={v1.mean():.3f}, SD={v1.std():.3f}")
        st.markdown(f"**{col2_name}**: M={v2.mean():.3f}, SD={v2.std():.3f}")
        st.markdown(f"**t={t_stat:.3f}, p={t_p:.4f}, Cohen's d={cohens_d:.3f}**")

        sig = "유의한 차이가 있는 것으로 나타났다(p<.05)" if t_p < 0.05 else "유의한 차이가 없는 것으로 나타났다(p≥.05)"
        report = f"""[분석 방법]
{col1_name}과 {col2_name}의 차이를 검증하기 위해 대응표본 t-검정을 실시하였다.

[분석 결과]
{col1_name}(M={v1.mean():.3f}, SD={v1.std():.3f})에서 {col2_name}(M={v2.mean():.3f}, SD={v2.std():.3f})으로의 변화를 분석한 결과, t={t_stat:.3f}, p={t_p:.4f}로 {sig}
효과크기는 Cohen's d={cohens_d:.3f}이었다."""
        st.text_area("📝 논문용 리포트:", report, height=200)

else:  # ANOVA
    st.markdown("### 1️⃣ 데이터")
    opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
    if opt == "샘플":
        df = SAMPLE_ANOVA.copy()
    else:
        f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
        if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
        else: st.warning("파일 업로드 필요"); st.stop()
    st.dataframe(df, use_container_width=True)

    group_col = st.selectbox("그룹 변수", df.columns)
    value_col = st.selectbox("측정 변수", [c for c in df.columns if c != group_col])

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        groups = df[group_col].unique()
        group_data = [df[df[group_col]==g][value_col].dropna() for g in groups]

        # Levene
        lev_stat, lev_p = sp.levene(*group_data)

        # ANOVA
        f_stat, f_p = sp.f_oneway(*group_data)

        # 효과크기 eta-squared
        grand_mean = df[value_col].mean()
        ss_between = sum(len(g)*(g.mean()-grand_mean)**2 for g in group_data)
        ss_total = sum((df[value_col]-grand_mean)**2)
        eta_sq = ss_between / ss_total

        st.markdown("### 📊 기술통계")
        desc_rows = []
        for g, d in zip(groups, group_data):
            desc_rows.append({"그룹":g, "n":len(d), "평균":d.mean(), "표준편차":d.std()})
        st.dataframe(pd.DataFrame(desc_rows).round(3), use_container_width=True)

        st.markdown(f"**Levene 검정**: F={lev_stat:.3f}, p={lev_p:.4f}")
        st.markdown(f"**ANOVA**: F={f_stat:.3f}, p={f_p:.4f}, η²={eta_sq:.3f}")

        # 사후검정 Tukey
        if f_p < 0.05 and len(groups) > 2:
            st.markdown("### 🔍 사후검정 (Tukey HSD)")
            from statsmodels.stats.multicomp import pairwise_tukeyhsd
            tukey = pairwise_tukeyhsd(df[value_col], df[group_col], alpha=0.05)
            st.text(str(tukey))
            tukey_text = str(tukey)
        else:
            tukey_text = "사후검정 미실시 (ANOVA 결과 유의하지 않거나 집단 수 2개)"

        sig = "집단 간 유의한 차이가 있는 것으로 나타났다(p<.05)" if f_p < 0.05 else "집단 간 유의한 차이가 없는 것으로 나타났다(p≥.05)"
        desc_text = ", ".join([f"{g}(M={d.mean():.3f}, SD={d.std():.3f})" for g,d in zip(groups,group_data)])
        report = f"""[분석 방법]
{group_col}에 따른 {value_col}의 차이를 검증하기 위해 일원배치 분산분석(One-way ANOVA)을 실시하였다.

[분석 결과]
각 집단의 기술통계량은 {desc_text}이었다.
분산분석 결과, F={f_stat:.3f}, p={f_p:.4f}, η²={eta_sq:.3f}으로 {sig}

{tukey_text}"""
        st.text_area("📝 논문용 리포트:", report, height=300)

        buf = io.BytesIO()
        pd.DataFrame(desc_rows).to_excel(buf, index=False, engine="xlsxwriter")
        st.download_button("📥 다운로드", buf.getvalue(), "ANOVA_결과.xlsx")

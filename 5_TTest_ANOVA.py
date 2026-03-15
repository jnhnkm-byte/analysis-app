import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats as sp
import io

st.title("🔀 비모수 검정")

analysis = st.selectbox("분석 유형", [
    "Mann-Whitney U (독립 2집단)",
    "Wilcoxon 부호순위 (대응 2집단)",
    "Kruskal-Wallis (독립 3집단+)",
    "Friedman (반복측정)"
])

SAMPLE_2G = pd.DataFrame({"그룹":["A"]*10+["B"]*10,
    "점수":[45,38,52,41,39,48,44,36,50,43, 32,28,35,30,27,33,31,29,34,26]})
SAMPLE_PAIRED = pd.DataFrame({"사전":[65,70,72,68,74,69,71,73,67,76],
    "사후":[78,82,80,75,85,79,83,81,74,88]})
SAMPLE_3G = pd.DataFrame({"그룹":["A"]*7+["B"]*7+["C"]*7,
    "점수":[85,88,82,90,87,84,86, 78,75,80,72,76,74,77, 92,95,88,97,93,90,94]})
SAMPLE_RM = pd.DataFrame({"시점1":[5,6,4,7,5,6,4,7,5,6],
    "시점2":[7,8,6,8,7,8,6,9,7,8], "시점3":[9,10,8,10,9,10,8,10,9,9]})

opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)

if "Mann" in analysis:
    df = SAMPLE_2G.copy() if opt=="샘플" else None
elif "Wilcoxon" in analysis:
    df = SAMPLE_PAIRED.copy() if opt=="샘플" else None
elif "Kruskal" in analysis:
    df = SAMPLE_3G.copy() if opt=="샘플" else None
else:
    df = SAMPLE_RM.copy() if opt=="샘플" else None

if df is None:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else: st.stop()

st.dataframe(df, use_container_width=True)

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    if "Mann" in analysis:
        grp_col = st.session_state.get("grp", df.columns[0])
        val_col = st.session_state.get("val", df.columns[1])
        grp_col = df.columns[0]; val_col = df.columns[1]
        groups = df[grp_col].unique()
        g1 = df[df[grp_col]==groups[0]][val_col]
        g2 = df[df[grp_col]==groups[1]][val_col]
        stat, p = sp.mannwhitneyu(g1, g2, alternative='two-sided')
        # 효과크기 r
        n = len(g1)+len(g2)
        z = sp.norm.ppf(p/2)
        r = abs(z)/np.sqrt(n)

        st.markdown(f"**Mann-Whitney U = {stat:.3f}, p = {p:.4f}, r = {r:.3f}**")
        sig = "유의한 차이가 있었다(p<.05)" if p < 0.05 else "유의한 차이가 없었다(p≥.05)"
        report = f"""[분석 방법]\n두 집단 간 차이를 검증하기 위해 Mann-Whitney U 검정을 실시하였다.\n\n[분석 결과]\n{groups[0]}(Mdn={g1.median():.2f})과 {groups[1]}(Mdn={g2.median():.2f}) 간 Mann-Whitney U 검정 결과, U={stat:.3f}, p={p:.4f}로 {sig}\n효과크기는 r={r:.3f}이었다."""
        st.text_area("📝 논문용 리포트:", report, height=200)

    elif "Wilcoxon" in analysis:
        c1, c2 = df.columns[0], df.columns[1]
        stat, p = sp.wilcoxon(df[c1], df[c2])
        r = abs(sp.norm.ppf(p/2)) / np.sqrt(len(df))
        st.markdown(f"**Wilcoxon W = {stat:.3f}, p = {p:.4f}, r = {r:.3f}**")
        sig = "유의한 차이가 있었다(p<.05)" if p < 0.05 else "유의한 차이가 없었다(p≥.05)"
        report = f"""[분석 방법]\n{c1}과 {c2}의 차이를 검증하기 위해 Wilcoxon 부호순위 검정을 실시하였다.\n\n[분석 결과]\n{c1}(Mdn={df[c1].median():.2f})에서 {c2}(Mdn={df[c2].median():.2f})로의 변화에 대해 Wilcoxon 검정 결과, W={stat:.3f}, p={p:.4f}로 {sig}\n효과크기는 r={r:.3f}이었다."""
        st.text_area("📝 논문용 리포트:", report, height=200)

    elif "Kruskal" in analysis:
        grp_col = df.columns[0]; val_col = df.columns[1]
        groups = df[grp_col].unique()
        group_data = [df[df[grp_col]==g][val_col] for g in groups]
        stat, p = sp.kruskal(*group_data)
        # eta-squared H
        n = len(df)
        eta_h = (stat - len(groups) + 1) / (n - len(groups))
        st.markdown(f"**Kruskal-Wallis H = {stat:.3f}, p = {p:.4f}, η²H = {eta_h:.3f}**")

        # 사후검정 Dunn (간이)
        if p < 0.05:
            st.markdown("**사후검정 (Bonferroni 보정 Mann-Whitney):**")
            from itertools import combinations
            pairs = list(combinations(range(len(groups)), 2))
            bonf = 0.05 / len(pairs)
            for i, j in pairs:
                u, pv = sp.mannwhitneyu(group_data[i], group_data[j])
                sig_mark = "✅ 유의" if pv < bonf else "❌ 비유의"
                st.markdown(f"  {groups[i]} vs {groups[j]}: U={u:.1f}, p={pv:.4f} {sig_mark}")

        report = f"""[분석 방법]\n세 집단 이상의 차이를 검증하기 위해 Kruskal-Wallis H 검정을 실시하였다.\n\n[분석 결과]\nKruskal-Wallis 검정 결과, H={stat:.3f}(p={p:.4f})로 {'집단 간 유의한 차이가 있었다' if p < 0.05 else '유의한 차이가 없었다'}."""
        st.text_area("📝 논문용 리포트:", report, height=200)

    else:  # Friedman
        cols = df.columns.tolist()
        stat, p = sp.friedmanchisquare(*[df[c] for c in cols])
        st.markdown(f"**Friedman χ² = {stat:.3f}, p = {p:.4f}**")
        report = f"""[분석 방법]\n반복측정 데이터의 차이를 검증하기 위해 Friedman 검정을 실시하였다.\n\n[분석 결과]\nFriedman 검정 결과, χ²={stat:.3f}(p={p:.4f})로 {'시점 간 유의한 차이가 있었다' if p < 0.05 else '유의한 차이가 없었다'}."""
        st.text_area("📝 논문용 리포트:", report, height=150)

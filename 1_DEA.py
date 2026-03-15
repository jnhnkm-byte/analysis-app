import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("🧪 실험설계 분석")
st.markdown("다양한 실험설계 기법: 완전무작위, 무작위블록, 반복측정, 요인설계, 라틴방격, 공분산분석(ANCOVA)을 지원합니다.")

design_type = st.selectbox("실험설계 유형", [
    "완전무작위설계 (CRD)",
    "무작위완전블록설계 (RCBD)",
    "반복측정설계 (Repeated Measures)",
    "이원배치 요인설계 (Two-way Factorial)",
    "라틴방격설계 (Latin Square)",
    "공분산분석 (ANCOVA)",
    "분할구설계 (Split-Plot)",
])

# ===== 샘플 데이터 생성 =====
np.random.seed(42)

if design_type == "완전무작위설계 (CRD)":
    st.markdown("#### 완전무작위설계: 처리 효과를 비교합니다")
    SAMPLE = pd.DataFrame({
        "처리": ["A"]*10 + ["B"]*10 + ["C"]*10,
        "반응값": np.concatenate([
            np.random.normal(50, 5, 10),
            np.random.normal(55, 5, 10),
            np.random.normal(60, 5, 10),
        ]).round(1),
    })

elif design_type == "무작위완전블록설계 (RCBD)":
    st.markdown("#### 무작위완전블록설계: 블록 효과를 통제하고 처리 효과를 비교합니다")
    rows = []
    for b in range(1, 6):
        for t in ["A","B","C"]:
            val = 50 + {"A":0,"B":5,"C":10}[t] + b*2 + np.random.normal(0, 3)
            rows.append({"블록": f"블록{b}", "처리": t, "반응값": round(val, 1)})
    SAMPLE = pd.DataFrame(rows)

elif design_type == "반복측정설계 (Repeated Measures)":
    st.markdown("#### 반복측정설계: 동일 피험자의 시간별 변화를 비교합니다")
    rows = []
    for s in range(1, 16):
        base = np.random.normal(50, 8)
        for t, label in enumerate(["사전","중간","사후"]):
            val = base + t * 5 + np.random.normal(0, 3)
            rows.append({"피험자": f"S{s}", "시점": label, "점수": round(val, 1)})
    SAMPLE = pd.DataFrame(rows)

elif design_type == "이원배치 요인설계 (Two-way Factorial)":
    st.markdown("#### 이원배치 요인설계: 두 요인의 주효과 및 상호작용을 분석합니다")
    rows = []
    for a in ["저","중","고"]:
        for b in ["남","여"]:
            for _ in range(8):
                val = 50 + {"저":0,"중":5,"고":10}[a] + {"남":0,"여":3}[b] + \
                      {"저":{"남":0,"여":0},"중":{"남":2,"여":-1},"고":{"남":4,"여":-2}}[a][b] + \
                      np.random.normal(0, 4)
                rows.append({"요인A_수준": a, "요인B_성별": b, "반응값": round(val, 1)})
    SAMPLE = pd.DataFrame(rows)

elif design_type == "라틴방격설계 (Latin Square)":
    st.markdown("#### 라틴방격설계: 두 방향의 블록 효과를 동시에 통제합니다")
    latin = [["A","B","C","D"],["B","C","D","A"],["C","D","A","B"],["D","A","B","C"]]
    rows = []
    for i in range(4):
        for j in range(4):
            t = latin[i][j]
            val = 50 + {"A":0,"B":5,"C":10,"D":15}[t] + i*2 + j*1.5 + np.random.normal(0, 3)
            rows.append({"행블록": f"행{i+1}", "열블록": f"열{j+1}", "처리": t, "반응값": round(val, 1)})
    SAMPLE = pd.DataFrame(rows)

elif design_type == "공분산분석 (ANCOVA)":
    st.markdown("#### 공분산분석: 공변량의 효과를 통제한 후 처리 효과를 비교합니다")
    rows = []
    for g in ["통제","실험A","실험B"]:
        for _ in range(12):
            pre = np.random.normal(50, 10)
            post = pre + {"통제":2,"실험A":8,"실험B":15}[g] + np.random.normal(0, 5)
            rows.append({"집단": g, "사전점수": round(pre, 1), "사후점수": round(post, 1)})
    SAMPLE = pd.DataFrame(rows)

elif design_type == "분할구설계 (Split-Plot)":
    st.markdown("#### 분할구설계: 주구(whole-plot)와 세구(sub-plot) 요인을 구분합니다")
    rows = []
    for wp in ["온도_저","온도_고"]:
        for block in range(1, 5):
            for sp in ["첨가제A","첨가제B","첨가제C"]:
                val = 50 + {"온도_저":0,"온도_고":10}[wp] + {"첨가제A":0,"첨가제B":5,"첨가제C":8}[sp] + \
                      block * 1.5 + np.random.normal(0, 3)
                rows.append({"주구_온도": wp, "블록": f"블록{block}", "세구_첨가제": sp, "반응값": round(val, 1)})
    SAMPLE = pd.DataFrame(rows)

# 데이터 선택
opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
if opt == "샘플":
    df = SAMPLE.copy()
else:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f:
        df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else:
        st.stop()

st.dataframe(df, use_container_width=True)

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    from scipy import stats as sp_stats

    if design_type == "완전무작위설계 (CRD)":
        groups = df["처리"].unique()
        group_data = [df[df["처리"]==g]["반응값"].values for g in groups]

        f_stat, p_val = sp_stats.f_oneway(*group_data)

        st.markdown("### 📊 일원배치 ANOVA (CRD)")
        c1, c2 = st.columns(2)
        c1.metric("F 통계량", f"{f_stat:.4f}")
        c2.metric("p-value", f"{p_val:.4f}")

        # 기술통계
        desc = df.groupby("처리")["반응값"].agg(["count","mean","std","min","max"]).round(3)
        desc.columns = ["n","평균","표준편차","최소","최대"]
        st.dataframe(desc, use_container_width=True)

        # 사후검정
        if p_val < 0.05:
            from itertools import combinations
            st.markdown("### 📋 사후검정 (Tukey HSD 근사)")
            pairs = list(combinations(range(len(groups)), 2))
            post_hoc = []
            for i, j in pairs:
                t_stat, t_p = sp_stats.ttest_ind(group_data[i], group_data[j])
                p_adj = min(t_p * len(pairs), 1.0)  # Bonferroni
                post_hoc.append({
                    "비교": f"{groups[i]} vs {groups[j]}",
                    "평균차": round(group_data[i].mean() - group_data[j].mean(), 3),
                    "t값": round(t_stat, 4),
                    "p(Bonf.)": round(p_adj, 4),
                    "유의": "✅" if p_adj < 0.05 else "❌",
                })
            st.dataframe(pd.DataFrame(post_hoc), use_container_width=True)

        # 효과크기
        grand_mean = df["반응값"].mean()
        ss_between = sum(len(gd) * (gd.mean() - grand_mean)**2 for gd in group_data)
        ss_total = ((df["반응값"] - grand_mean)**2).sum()
        eta_sq = ss_between / ss_total
        st.metric("효과크기 (η²)", f"{eta_sq:.4f}")

        # 플롯
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(group_data, labels=groups)
        ax.set_ylabel("반응값"); ax.set_title("처리별 분포")
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법] 완전무작위설계(CRD)에 의한 일원배치 분산분석을 실시하였다.
[결과] F={f_stat:.3f}, p={p_val:.4f}로 처리 간 차이가 {'유의하였다' if p_val<0.05 else '유의하지 않았다'}(p{'<' if p_val<0.05 else '≥'}.05). η²={eta_sq:.4f}."""

    elif design_type == "무작위완전블록설계 (RCBD)":
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        model = ols('반응값 ~ C(처리) + C(블록)', data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        st.markdown("### 📊 RCBD ANOVA")
        st.dataframe(anova_table.round(4), use_container_width=True)

        desc = df.groupby("처리")["반응값"].agg(["mean","std"]).round(3)
        st.dataframe(desc, use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        df.boxplot(column="반응값", by="처리", ax=axes[0])
        axes[0].set_title("처리별 분포")
        for b in df["블록"].unique():
            bdf = df[df["블록"]==b]
            axes[1].plot(bdf["처리"], bdf["반응값"], 'o-', label=b)
        axes[1].set_title("블록별 프로파일"); axes[1].legend()
        plt.tight_layout(); st.pyplot(fig)

        p_treat = anova_table.loc["C(처리)","PR(>F)"]
        report = f"""[분석 방법] 무작위완전블록설계(RCBD) 분산분석을 실시하였다.
[결과] 처리 효과: F={anova_table.loc['C(처리)','F']:.3f}, p={p_treat:.4f} → {'유의' if p_treat<0.05 else '비유의'}"""

    elif design_type == "반복측정설계 (Repeated Measures)":
        groups = df["시점"].unique()
        group_data = [df[df["시점"]==g]["점수"].values for g in groups]

        f_stat, p_val = sp_stats.f_oneway(*group_data)

        st.markdown("### 📊 반복측정 분석")
        c1, c2 = st.columns(2)
        c1.metric("F 통계량", f"{f_stat:.4f}")
        c2.metric("p-value", f"{p_val:.4f}")

        desc = df.groupby("시점")["점수"].agg(["mean","std"]).round(3)
        st.dataframe(desc, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 5))
        means = df.groupby("시점")["점수"].mean()
        sems = df.groupby("시점")["점수"].sem()
        ax.bar(means.index, means.values, yerr=sems.values, capsize=5, color=['#42a5f5','#66bb6a','#ff7043'])
        ax.set_ylabel("점수 평균"); ax.set_title("시점별 평균 비교")
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법] 반복측정 분산분석을 실시하였다.
[결과] F={f_stat:.3f}, p={p_val:.4f}로 시점 간 차이가 {'유의하였다' if p_val<0.05 else '유의하지 않았다'}."""

    elif design_type == "이원배치 요인설계 (Two-way Factorial)":
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        model = ols('반응값 ~ C(요인A_수준) * C(요인B_성별)', data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        st.markdown("### 📊 이원배치 ANOVA (주효과 + 상호작용)")
        st.dataframe(anova_table.round(4), use_container_width=True)

        desc = df.groupby(["요인A_수준","요인B_성별"])["반응값"].agg(["mean","std","count"]).round(3)
        st.dataframe(desc, use_container_width=True)

        # 상호작용 플롯
        fig, ax = plt.subplots(figsize=(8, 5))
        for gender in df["요인B_성별"].unique():
            sub = df[df["요인B_성별"]==gender].groupby("요인A_수준")["반응값"].mean()
            ax.plot(sub.index, sub.values, 'o-', label=gender, lw=2)
        ax.set_xlabel("요인A"); ax.set_ylabel("반응값 평균")
        ax.set_title("상호작용 플롯"); ax.legend()
        plt.tight_layout(); st.pyplot(fig)

        p_int = anova_table.iloc[2, 3] if len(anova_table) > 2 else 1
        report = f"""[분석 방법] 이원배치 요인설계 분산분석을 실시하였다.
[결과] 상호작용효과 p={p_int:.4f} → {'유의' if p_int<0.05 else '비유의'}"""

    elif design_type == "라틴방격설계 (Latin Square)":
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        model = ols('반응값 ~ C(처리) + C(행블록) + C(열블록)', data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        st.markdown("### 📊 라틴방격 ANOVA")
        st.dataframe(anova_table.round(4), use_container_width=True)

        desc = df.groupby("처리")["반응값"].agg(["mean","std"]).round(3)
        st.dataframe(desc, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 5))
        df.boxplot(column="반응값", by="처리", ax=ax)
        ax.set_title("처리별 분포")
        plt.tight_layout(); st.pyplot(fig)

        p_treat = anova_table.loc["C(처리)","PR(>F)"]
        report = f"""[분석 방법] 라틴방격설계 분산분석을 실시하였다.
[결과] 처리 효과: F={anova_table.loc['C(처리)','F']:.3f}, p={p_treat:.4f}"""

    elif design_type == "공분산분석 (ANCOVA)":
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        model = ols('사후점수 ~ C(집단) + 사전점수', data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        st.markdown("### 📊 ANCOVA 결과")
        st.dataframe(anova_table.round(4), use_container_width=True)

        st.markdown("### 📋 조정 평균 (Adjusted Means)")
        grand_cov_mean = df["사전점수"].mean()
        adj_means = []
        for g in df["집단"].unique():
            sub = df[df["집단"]==g]
            raw_mean = sub["사후점수"].mean()
            cov_mean = sub["사전점수"].mean()
            b = model.params.get("사전점수", 0)
            adj = raw_mean - b * (cov_mean - grand_cov_mean)
            adj_means.append({"집단": g, "원래 평균": round(raw_mean, 3), "조정 평균": round(adj, 3)})
        st.dataframe(pd.DataFrame(adj_means), use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for g in df["집단"].unique():
            sub = df[df["집단"]==g]
            axes[0].scatter(sub["사전점수"], sub["사후점수"], label=g, alpha=0.7)
        axes[0].set_xlabel("사전점수"); axes[0].set_ylabel("사후점수")
        axes[0].set_title("사전-사후 산점도"); axes[0].legend()

        adj_df = pd.DataFrame(adj_means)
        axes[1].bar(adj_df["집단"], adj_df["조정 평균"], color=['#90caf9','#66bb6a','#ff7043'])
        axes[1].set_ylabel("조정 평균"); axes[1].set_title("집단별 조정 평균")
        plt.tight_layout(); st.pyplot(fig)

        p_group = anova_table.loc["C(집단)","PR(>F)"]
        report = f"""[분석 방법] 사전점수를 공변량으로 통제한 공분산분석(ANCOVA)을 실시하였다.
[결과] 집단 효과: F={anova_table.loc['C(집단)','F']:.3f}, p={p_group:.4f} → {'유의' if p_group<0.05 else '비유의'}"""

    elif design_type == "분할구설계 (Split-Plot)":
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        model = ols('반응값 ~ C(주구_온도) * C(세구_첨가제) + C(블록)', data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        st.markdown("### 📊 분할구설계 ANOVA")
        st.dataframe(anova_table.round(4), use_container_width=True)

        desc = df.groupby(["주구_온도","세구_첨가제"])["반응값"].agg(["mean","std"]).round(3)
        st.dataframe(desc, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 5))
        for wp in df["주구_온도"].unique():
            sub = df[df["주구_온도"]==wp].groupby("세구_첨가제")["반응값"].mean()
            ax.plot(sub.index, sub.values, 'o-', label=wp, lw=2)
        ax.set_xlabel("세구 첨가제"); ax.set_ylabel("반응값 평균")
        ax.set_title("분할구 상호작용 플롯"); ax.legend()
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법] 분할구설계 분산분석을 실시하였다.
[결과]\n{anova_table.to_string()}"""

    st.markdown("---")
    st.text_area("📝 논문용 리포트:", report, height=200)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        if 'anova_table' in dir():
            anova_table.to_excel(w, sheet_name="ANOVA")
        if 'desc' in dir():
            desc.to_excel(w, sheet_name="기술통계")
    st.download_button("📥 Excel 다운로드", buf.getvalue(), "실험설계_결과.xlsx")

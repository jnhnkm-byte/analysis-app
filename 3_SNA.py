import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("📐 회귀분석")

SAMPLE = pd.DataFrame({
    "매출액": [120,150,130,170,160,140,180,155,145,165,175,135,190,148,158],
    "광고비": [20,25,22,30,28,24,35,27,23,29,32,21,38,26,28],
    "직원수": [10,12,11,15,14,12,18,13,11,14,16,10,20,12,13],
    "경력년수": [5,8,6,12,10,7,15,9,6,11,13,5,18,8,9],
})
SAMPLE_LOGIT = pd.DataFrame({
    "성공여부": [0,0,0,1,1,0,1,1,0,1,1,0,1,0,1],
    "투자금": [10,15,12,30,28,14,35,32,11,25,33,13,40,16,27],
    "팀원수": [2,3,2,5,4,3,6,5,2,4,5,2,7,3,4],
})

reg_type = st.selectbox("분석 유형", ["선형 회귀분석", "로지스틱 회귀분석"])

if reg_type == "선형 회귀분석":
    opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
    if opt == "샘플": df = SAMPLE.copy()
    else:
        f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
        if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
        else: st.stop()
    st.dataframe(df, use_container_width=True)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    y_col = st.selectbox("종속변수 (Y)", num_cols)
    x_cols = st.multiselect("독립변수 (X)", [c for c in num_cols if c != y_col],
                            default=[c for c in num_cols if c != y_col][:2])
    if not x_cols: st.warning("독립변수를 선택해 주세요."); st.stop()

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        X = df[x_cols].astype(float)
        y = df[y_col].astype(float)
        X_const = sm.add_constant(X)
        model = sm.OLS(y, X_const).fit()

        st.markdown("### 📊 회귀분석 결과")
        st.text(model.summary().as_text())

        # 주요 지표
        st.markdown("### 📈 주요 지표")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("R²", f"{model.rsquared:.4f}")
        c2.metric("Adj. R²", f"{model.rsquared_adj:.4f}")
        c3.metric("F-statistic", f"{model.fvalue:.3f}")
        c4.metric("F p-value", f"{model.f_pvalue:.4f}")

        # 계수
        st.markdown("### 📋 회귀계수")
        coef_df = pd.DataFrame({
            "변수": model.params.index,
            "계수(B)": model.params.values.round(4),
            "표준오차": model.bse.values.round(4),
            "t값": model.tvalues.values.round(4),
            "p값": model.pvalues.values.round(4),
        })
        st.dataframe(coef_df, use_container_width=True)

        # VIF
        if len(x_cols) > 1:
            st.markdown("### 🔍 다중공선성 (VIF)")
            vif_data = []
            for i, col in enumerate(x_cols):
                vif_val = variance_inflation_factor(X.values, i)
                vif_data.append({"변수": col, "VIF": round(vif_val, 3),
                                "판정": "⚠️ 주의(>5)" if vif_val > 5 else ("❌ 심각(>10)" if vif_val > 10 else "✅ 양호")})
            st.dataframe(pd.DataFrame(vif_data), use_container_width=True)

        # 잔차 플롯
        st.markdown("### 📉 잔차 분석")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].scatter(model.fittedvalues, model.resid, alpha=0.6)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel("Fitted"); axes[0].set_ylabel("Residuals"); axes[0].set_title("Residuals vs Fitted")
        from scipy import stats as sp_stats
        sp_stats.probplot(model.resid, plot=axes[1])
        axes[1].set_title("Q-Q Plot")
        plt.tight_layout(); st.pyplot(fig)

        # 리포트
        coef_texts = []
        for idx, row in coef_df.iterrows():
            if row["변수"] == "const": continue
            sig = "유의하였다(p<.05)" if row["p값"] < 0.05 else "유의하지 않았다(p≥.05)"
            coef_texts.append(f"  {row['변수']}의 회귀계수는 B={row['계수(B)']:.3f}(t={row['t값']:.3f}, p={row['p값']:.4f})로 {sig}")

        report = f"""[분석 방법]
{y_col}에 대한 {', '.join(x_cols)}의 영향을 검증하기 위해 다중회귀분석을 실시하였다.

[분석 결과]
회귀모형은 통계적으로 {'유의하였다' if model.f_pvalue < 0.05 else '유의하지 않았다'}(F={model.fvalue:.3f}, p={model.f_pvalue:.4f}).
모형의 설명력은 R²={model.rsquared:.3f}, 수정된 R²={model.rsquared_adj:.3f}이었다.
각 독립변수의 영향을 살펴보면 다음과 같다.
{chr(10).join(coef_texts)}"""
        st.text_area("📝 논문용 리포트:", report, height=250)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
            coef_df.to_excel(w, sheet_name="회귀계수", index=False)
        st.download_button("📥 다운로드", buf.getvalue(), "회귀분석_결과.xlsx")

else:  # 로지스틱
    opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
    if opt == "샘플": df = SAMPLE_LOGIT.copy()
    else:
        f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
        if f: df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
        else: st.stop()
    st.dataframe(df, use_container_width=True)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    y_col = st.selectbox("종속변수 (0/1)", num_cols)
    x_cols = st.multiselect("독립변수", [c for c in num_cols if c != y_col],
                            default=[c for c in num_cols if c != y_col])

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm
        X = sm.add_constant(df[x_cols].astype(float))
        y = df[y_col].astype(float)
        model = sm.Logit(y, X).fit(disp=0)

        st.markdown("### 📊 로지스틱 회귀 결과")
        st.text(model.summary().as_text())

        # 오즈비
        st.markdown("### 📋 오즈비 (Odds Ratio)")
        or_df = pd.DataFrame({
            "변수": model.params.index,
            "계수(B)": model.params.values.round(4),
            "오즈비(OR)": np.exp(model.params.values).round(4),
            "p값": model.pvalues.values.round(4),
        })
        st.dataframe(or_df, use_container_width=True)

        # 분류 정확도
        pred = (model.predict(X) >= 0.5).astype(int)
        acc = (pred == y).mean()
        st.metric("분류 정확도", f"{acc*100:.1f}%")

        coef_texts = []
        for _, row in or_df.iterrows():
            if row["변수"] == "const": continue
            sig = "유의하였다(p<.05)" if row["p값"] < 0.05 else "유의하지 않았다(p≥.05)"
            coef_texts.append(f"  {row['변수']}: B={row['계수(B)']:.3f}, OR={row['오즈비(OR)']:.3f}, p={row['p값']:.4f}로 {sig}")

        report = f"""[분석 방법]
{y_col}에 영향을 미치는 요인을 분석하기 위해 이항 로지스틱 회귀분석을 실시하였다.

[분석 결과]
모형의 분류 정확도는 {acc*100:.1f}%였다. 각 독립변수의 영향은 다음과 같다.
{chr(10).join(coef_texts)}"""
        st.text_area("📝 논문용 리포트:", report, height=200)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("📐 다중회귀분석 (심화)")
st.markdown("다중회귀분석의 가정 진단 및 위배 시 대안 모형을 자동으로 제안합니다.")

SAMPLE = pd.DataFrame({
    "매출액": [120,150,130,170,160,140,180,155,145,165,175,135,190,148,158,
              125,168,142,177,153,138,185,162,147,172,132,195,151,163,144],
    "광고비": [20,25,22,30,28,24,35,27,23,29,32,21,38,26,28,
              21,29,23,33,25,22,36,28,24,31,20,40,25,27,23],
    "직원수": [10,12,11,15,14,12,18,13,11,14,16,10,20,12,13,
              10,14,11,17,12,11,19,14,12,15,10,22,12,13,11],
    "경력년수": [5,8,6,12,10,7,15,9,6,11,13,5,18,8,9,
                5,10,7,14,8,6,16,10,7,12,5,20,8,10,6],
    "만족도": [3.2,3.8,3.5,4.2,4.0,3.6,4.5,3.9,3.4,4.1,4.3,3.3,4.8,3.7,4.0,
              3.3,4.1,3.5,4.4,3.8,3.5,4.6,4.0,3.6,4.2,3.2,4.9,3.7,4.0,3.5],
})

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

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
y_col = st.selectbox("종속변수 (Y)", num_cols)
x_cols = st.multiselect("독립변수 (X)", [c for c in num_cols if c != y_col],
                        default=[c for c in num_cols if c != y_col][:3])

if not x_cols:
    st.warning("독립변수를 1개 이상 선택해 주세요.")
    st.stop()

analysis_type = st.selectbox("분석 모형", [
    "OLS (일반 최소제곱)",
    "단계적 회귀 (Stepwise)",
    "릿지 회귀 (Ridge)",
    "라쏘 회귀 (Lasso)",
    "Elastic Net",
    "가중최소제곱 (WLS)",
    "로버스트 회귀 (Robust)",
])

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey
    from statsmodels.stats.stattools import durbin_watson
    from scipy import stats as sp_stats

    X = df[x_cols].astype(float)
    y = df[y_col].astype(float)

    # === 1. OLS 기본 분석 ===
    X_const = sm.add_constant(X)
    ols_model = sm.OLS(y, X_const).fit()

    if analysis_type == "OLS (일반 최소제곱)":
        model = ols_model
        st.markdown("### 📊 OLS 다중회귀분석 결과")
        st.text(model.summary().as_text())

    elif analysis_type == "단계적 회귀 (Stepwise)":
        st.markdown("### 📊 전진선택법 (Forward Selection)")
        remaining = list(x_cols)
        selected = []
        best_aic = np.inf

        while remaining:
            aic_candidates = {}
            for var in remaining:
                trial = selected + [var]
                Xt = sm.add_constant(df[trial].astype(float))
                m = sm.OLS(y, Xt).fit()
                aic_candidates[var] = m.aic
            best_var = min(aic_candidates, key=aic_candidates.get)
            if aic_candidates[best_var] < best_aic:
                best_aic = aic_candidates[best_var]
                selected.append(best_var)
                remaining.remove(best_var)
                st.write(f"✅ Step {len(selected)}: +{best_var} (AIC={best_aic:.2f})")
            else:
                break

        X_final = sm.add_constant(df[selected].astype(float))
        model = sm.OLS(y, X_final).fit()
        st.success(f"최종 선택 변수: {', '.join(selected)}")
        st.text(model.summary().as_text())

    elif analysis_type in ["릿지 회귀 (Ridge)", "라쏘 회귀 (Lasso)", "Elastic Net"]:
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge, Lasso, ElasticNet
        from sklearn.model_selection import cross_val_score

        alpha = st.slider("정규화 강도 (alpha)", 0.01, 10.0, 1.0, 0.01)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        if "릿지" in analysis_type:
            sk_model = Ridge(alpha=alpha)
            name = "Ridge"
        elif "라쏘" in analysis_type:
            sk_model = Lasso(alpha=alpha)
            name = "Lasso"
        else:
            l1_ratio = st.slider("L1 비율", 0.0, 1.0, 0.5, 0.05)
            sk_model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
            name = "Elastic Net"

        sk_model.fit(X_scaled, y)
        cv_scores = cross_val_score(sk_model, X_scaled, y, cv=min(5, len(y)), scoring='r2')

        st.markdown(f"### 📊 {name} 회귀 결과")

        coef_df = pd.DataFrame({
            "변수": x_cols,
            "표준화 계수": np.round(sk_model.coef_, 4),
            "선택 여부": ["✅ 선택" if abs(c) > 0.001 else "❌ 제거" for c in sk_model.coef_]
        })
        st.dataframe(coef_df, use_container_width=True)
        st.metric("R² (훈련)", f"{sk_model.score(X_scaled, y):.4f}")
        st.metric("R² (5-fold CV 평균)", f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        model = ols_model  # for assumption check below

        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ['#1976d2' if abs(c) > 0.001 else '#ccc' for c in sk_model.coef_]
        ax.barh(x_cols, sk_model.coef_, color=colors)
        ax.set_xlabel("표준화 계수")
        ax.set_title(f"{name} 계수")
        ax.axvline(x=0, color='r', linestyle='--', alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)

    elif analysis_type == "가중최소제곱 (WLS)":
        st.markdown("### 📊 가중최소제곱 (WLS) — 이분산성 보정")
        ols_resid = ols_model.resid
        weights = 1.0 / (ols_resid ** 2 + 0.01)
        model = sm.WLS(y, X_const, weights=weights).fit()
        st.text(model.summary().as_text())
        st.info("💡 OLS 잔차의 역수를 가중치로 사용하여 이분산성을 보정합니다.")

    elif analysis_type == "로버스트 회귀 (Robust)":
        st.markdown("### 📊 로버스트 회귀 (RLM) — 이상치 영향 최소화")
        model = sm.RLM(y, X_const, M=sm.robust.norms.HuberT()).fit()
        st.text(model.summary().as_text())
        st.info("💡 Huber's T 규범으로 이상치의 영향을 줄입니다.")

    # === 2. 가정 진단 (모든 모형 공통) ===
    st.markdown("---")
    st.markdown("## 🔍 회귀 가정 진단")

    resid = ols_model.resid
    fitted = ols_model.fittedvalues

    # (1) 정규성
    sw_stat, sw_p = sp_stats.shapiro(resid)
    normal_ok = sw_p > 0.05

    # (2) 등분산성
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, X_const)
    homo_ok = bp_p > 0.05

    # (3) 자기상관
    dw_stat = durbin_watson(resid)
    autocorr_ok = 1.5 < dw_stat < 2.5

    # (4) 다중공선성
    vif_vals = []
    for i in range(len(x_cols)):
        vif_vals.append(variance_inflation_factor(X.values, i))
    multi_ok = all(v < 10 for v in vif_vals)

    # 진단 결과 표
    diag_data = [
        {"가정": "정규성 (Shapiro-Wilk)", "통계량": f"W={sw_stat:.4f}", "p값": f"{sw_p:.4f}",
         "판정": "✅ 충족" if normal_ok else "❌ 위배", "위배 시 대안": "Box-Cox 변환, 로버스트 회귀"},
        {"가정": "등분산성 (Breusch-Pagan)", "통계량": f"BP={bp_stat:.4f}", "p값": f"{bp_p:.4f}",
         "판정": "✅ 충족" if homo_ok else "❌ 위배", "위배 시 대안": "WLS, HC 표준오차, 로그변환"},
        {"가정": "독립성 (Durbin-Watson)", "통계량": f"DW={dw_stat:.4f}", "p값": "-",
         "판정": "✅ 충족" if autocorr_ok else "❌ 위배", "위배 시 대안": "GLS, Newey-West 표준오차"},
        {"가정": "다중공선성 (VIF)", "통계량": f"max={max(vif_vals):.2f}", "p값": "-",
         "판정": "✅ 충족" if multi_ok else "❌ 위배", "위배 시 대안": "릿지 회귀, 변수 제거, PCA"},
    ]
    st.dataframe(pd.DataFrame(diag_data), use_container_width=True)

    # VIF 상세
    vif_df = pd.DataFrame({"변수": x_cols, "VIF": np.round(vif_vals, 3),
                           "판정": ["✅ 양호" if v < 5 else ("⚠️ 주의" if v < 10 else "❌ 심각") for v in vif_vals]})
    st.dataframe(vif_df, use_container_width=True)

    # 진단 플롯
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 잔차 vs 적합값
    axes[0,0].scatter(fitted, resid, alpha=0.6, c='#1976d2')
    axes[0,0].axhline(y=0, color='r', linestyle='--')
    axes[0,0].set_xlabel("Fitted Values"); axes[0,0].set_ylabel("Residuals")
    axes[0,0].set_title("잔차 vs 적합값 (등분산성)")

    # Q-Q Plot
    sp_stats.probplot(resid, plot=axes[0,1])
    axes[0,1].set_title("Q-Q Plot (정규성)")

    # 잔차 히스토그램
    axes[1,0].hist(resid, bins=15, color='#42a5f5', edgecolor='white', density=True)
    xr = np.linspace(resid.min(), resid.max(), 100)
    axes[1,0].plot(xr, sp_stats.norm.pdf(xr, resid.mean(), resid.std()), 'r-')
    axes[1,0].set_title("잔차 분포 (정규성)")

    # Scale-Location
    std_resid = np.sqrt(np.abs(resid / resid.std()))
    axes[1,1].scatter(fitted, std_resid, alpha=0.6, c='#ff7043')
    axes[1,1].set_xlabel("Fitted Values"); axes[1,1].set_ylabel("√|Standardized Residuals|")
    axes[1,1].set_title("Scale-Location (등분산성)")

    plt.tight_layout()
    st.pyplot(fig)

    # 위배 시 자동 대안 제안
    violations = []
    if not normal_ok: violations.append("정규성")
    if not homo_ok: violations.append("등분산성")
    if not autocorr_ok: violations.append("독립성")
    if not multi_ok: violations.append("다중공선성")

    if violations:
        st.markdown("---")
        st.error(f"⚠️ 위배된 가정: **{', '.join(violations)}**")
        st.markdown("### 💡 권장 대안 모형")
        if not normal_ok:
            st.markdown("- **Box-Cox 변환** 또는 **로버스트 회귀(Robust Regression)** 적용 권장")
        if not homo_ok:
            st.markdown("- **가중최소제곱(WLS)** 또는 **이분산 일치 표준오차(HC)** 적용 권장")
        if not autocorr_ok:
            st.markdown("- **일반화최소제곱(GLS)** 또는 **Newey-West 표준오차** 적용 권장")
        if not multi_ok:
            st.markdown("- **릿지/라쏘 회귀** 또는 **변수 제거 / PCA** 적용 권장")
        st.info("위 '분석 모형' 드롭다운에서 대안 모형을 선택하여 재분석할 수 있습니다.")
    else:
        st.success("✅ 모든 회귀 가정이 충족되었습니다. OLS 결과를 신뢰할 수 있습니다.")

    # 논문용 리포트
    st.markdown("---")
    violation_text = f"다만, {', '.join(violations)} 가정이 위배되어 {analysis_type}을 적용하였다." if violations else "모든 가정이 충족되어 OLS 분석을 실시하였다."

    report = f"""[분석 방법]
{y_col}에 대한 {', '.join(x_cols)}의 영향을 검증하기 위해 다중회귀분석을 실시하였다.
회귀분석의 기본 가정 검증 결과, {violation_text}

[가정 진단]
- 정규성(Shapiro-Wilk): W={sw_stat:.4f}, p={sw_p:.4f} → {'충족' if normal_ok else '위배'}
- 등분산성(Breusch-Pagan): BP={bp_stat:.4f}, p={bp_p:.4f} → {'충족' if homo_ok else '위배'}
- 독립성(Durbin-Watson): DW={dw_stat:.4f} → {'충족' if autocorr_ok else '위배'}
- 다중공선성(VIF): max={max(vif_vals):.2f} → {'충족' if multi_ok else '위배'}

[분석 결과]
분석 모형: {analysis_type}
R²={ols_model.rsquared:.4f}, Adj.R²={ols_model.rsquared_adj:.4f}
F={ols_model.fvalue:.3f}, p={ols_model.f_pvalue:.4f}"""

    st.text_area("📝 논문용 리포트:", report, height=300)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        pd.DataFrame(diag_data).to_excel(w, sheet_name="가정진단", index=False)
        vif_df.to_excel(w, sheet_name="VIF", index=False)
    st.download_button("📥 Excel 다운로드", buf.getvalue(), "다중회귀_심화결과.xlsx")

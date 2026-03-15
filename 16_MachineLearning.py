import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io
from scipy import stats as sp_stats

st.title("🔍 통계 분석 가정 검정")
st.markdown("모든 분석 기법의 **기본 가정 충족 여부**를 체계적으로 진단합니다.")
st.markdown("데이터를 업로드하면 자동으로 해당 가정들을 검증하고, 위배 시 대안을 제안합니다.")

# ===== 데이터 =====
np.random.seed(42)
n = 100
SAMPLE = pd.DataFrame({
    "Y": np.random.normal(50, 10, n).round(1),
    "X1": np.random.normal(20, 5, n).round(1),
    "X2": np.random.normal(30, 8, n).round(1),
    "X3": np.random.normal(10, 3, n).round(1),
    "그룹": np.random.choice(["A","B","C"], n),
    "순서변수": np.random.choice([1,2,3,4,5], n),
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

st.dataframe(df.head(10), use_container_width=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object","category"]).columns.tolist()

test_category = st.selectbox("검정 범주", [
    "1. 정규성 검정 (Normality)",
    "2. 등분산성 검정 (Homoscedasticity)",
    "3. 독립성 / 자기상관 검정",
    "4. 다중공선성 검정 (Multicollinearity)",
    "5. 선형성 검정 (Linearity)",
    "6. 이상치 검정 (Outliers)",
    "7. 표본 적정성 검정 (KMO/Bartlett)",
    "8. 분산분석 가정 (ANOVA)",
    "9. 카이제곱 검정 가정",
    "10. 비모수 검정 필요성 판단",
    "⚡ 전체 자동 진단 (All-in-One)",
])

# ========================================
# 공통 함수
# ========================================
def normality_tests(data, name="변수"):
    """정규성 검정 모음"""
    results = []
    
    # Shapiro-Wilk
    if len(data) <= 5000:
        sw_stat, sw_p = sp_stats.shapiro(data)
        results.append({"검정":"Shapiro-Wilk","통계량":f"{sw_stat:.4f}","p":f"{sw_p:.4f}",
                       "판정":"✅ 정규" if sw_p>0.05 else "❌ 비정규",
                       "기준":"p > 0.05 → 정규성 충족"})
    
    # Kolmogorov-Smirnov
    ks_stat, ks_p = sp_stats.kstest(data, 'norm', args=(data.mean(), data.std()))
    results.append({"검정":"Kolmogorov-Smirnov","통계량":f"{ks_stat:.4f}","p":f"{ks_p:.4f}",
                   "판정":"✅ 정규" if ks_p>0.05 else "❌ 비정규",
                   "기준":"p > 0.05 → 정규성 충족"})
    
    # Anderson-Darling
    ad_result = sp_stats.anderson(data, dist='norm')
    ad_sig = ad_result.statistic < ad_result.critical_values[2]  # 5% level
    results.append({"검정":"Anderson-Darling","통계량":f"{ad_result.statistic:.4f}",
                   "p":f"CV(5%)={ad_result.critical_values[2]:.4f}",
                   "판정":"✅ 정규" if ad_sig else "❌ 비정규",
                   "기준":"통계량 < 임계값 → 정규성 충족"})
    
    # Jarque-Bera
    jb_stat, jb_p = sp_stats.jarque_bera(data)
    results.append({"검정":"Jarque-Bera","통계량":f"{jb_stat:.4f}","p":f"{jb_p:.4f}",
                   "판정":"✅ 정규" if jb_p>0.05 else "❌ 비정규",
                   "기준":"p > 0.05 → 정규성 충족 (왜도/첨도 기반)"})

    # D'Agostino-Pearson
    if len(data) >= 20:
        dp_stat, dp_p = sp_stats.normaltest(data)
        results.append({"검정":"D'Agostino-Pearson","통계량":f"{dp_stat:.4f}","p":f"{dp_p:.4f}",
                       "판정":"✅ 정규" if dp_p>0.05 else "❌ 비정규",
                       "기준":"p > 0.05 → 정규성 충족"})

    # 왜도/첨도
    skew = sp_stats.skew(data)
    kurt = sp_stats.kurtosis(data)
    skew_ok = abs(skew) < 2
    kurt_ok = abs(kurt) < 7
    results.append({"검정":"왜도(Skewness)","통계량":f"{skew:.4f}","p":"-",
                   "판정":"✅ 양호" if skew_ok else "⚠️ 편향",
                   "기준":"|왜도| < 2 → 양호 (West et al.)"})
    results.append({"검정":"첨도(Kurtosis)","통계량":f"{kurt:.4f}","p":"-",
                   "판정":"✅ 양호" if kurt_ok else "⚠️ 과대/과소",
                   "기준":"|첨도| < 7 → 양호 (West et al.)"})
    
    return results

def homoscedasticity_tests(y, X, resid, X_with_const):
    """등분산성 검정 모음"""
    from statsmodels.stats.diagnostic import het_breuschpagan, het_white, het_goldfeldquandt
    results = []
    
    # Breusch-Pagan
    try:
        bp_stat, bp_p, _, _ = het_breuschpagan(resid, X_with_const)
        results.append({"검정":"Breusch-Pagan","통계량":f"{bp_stat:.4f}","p":f"{bp_p:.4f}",
                       "판정":"✅ 등분산" if bp_p>0.05 else "❌ 이분산",
                       "기준":"p > 0.05 → 등분산성 충족"})
    except: pass
    
    # White
    try:
        w_stat, w_p, _, _ = het_white(resid, X_with_const)
        results.append({"검정":"White","통계량":f"{w_stat:.4f}","p":f"{w_p:.4f}",
                       "판정":"✅ 등분산" if w_p>0.05 else "❌ 이분산",
                       "기준":"p > 0.05 → 등분산성 충족 (비선형 포함)"})
    except: pass
    
    # Goldfeld-Quandt
    try:
        gq_stat, gq_p, _ = het_goldfeldquandt(y, X_with_const)
        results.append({"검정":"Goldfeld-Quandt","통계량":f"{gq_stat:.4f}","p":f"{gq_p:.4f}",
                       "판정":"✅ 등분산" if gq_p>0.05 else "❌ 이분산",
                       "기준":"p > 0.05 → 등분산성 충족"})
    except: pass
    
    return results

# ========================================
if st.button("🚀 검정 실행", type="primary", use_container_width=True):

    all_results = []
    recommendations = []

    # ========================================
    # 1. 정규성
    # ========================================
    if "정규성" in test_category or "전체" in test_category:
        st.markdown("## 1️⃣ 정규성 검정 (Normality Tests)")
        st.markdown("**관련 분석**: 회귀분석, t-검정, ANOVA, 요인분석, 판별분석, PROCESS 매개분석")

        test_vars = st.multiselect("검정할 변수", num_cols, default=num_cols[:3], key="norm_vars") if "전체" not in test_category else num_cols[:5]

        for var in test_vars:
            data = df[var].dropna()
            results = normality_tests(data, var)
            st.markdown(f"### 📊 {var}")
            st.dataframe(pd.DataFrame(results), use_container_width=True)
            all_results.extend(results)

            # Q-Q Plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            axes[0].hist(data, bins=20, density=True, alpha=0.7, color='#42a5f5', edgecolor='white')
            xr = np.linspace(data.min(), data.max(), 100)
            axes[0].plot(xr, sp_stats.norm.pdf(xr, data.mean(), data.std()), 'r-', lw=2)
            axes[0].set_title(f"{var} 히스토그램")

            sp_stats.probplot(data, plot=axes[1])
            axes[1].set_title("Q-Q Plot")

            axes[2].boxplot(data)
            axes[2].set_title("Box Plot")
            plt.tight_layout(); st.pyplot(fig)

            # 판정
            non_normal = any("❌" in r["판정"] for r in results if "검정" in r["검정"])
            if non_normal:
                recommendations.append(f"⚠️ {var}: 정규성 위배 → 비모수 검정, 로그/Box-Cox 변환, 강건 회귀 권장")

        st.markdown("""
        #### 📚 정규성 검정 가이드
        | 검정 | 특징 | 권장 상황 |
        |------|------|-----------|
        | Shapiro-Wilk | 가장 검정력 높음 | n ≤ 5000 |
        | Kolmogorov-Smirnov | 대표본 적합 | n > 5000 |
        | Anderson-Darling | 꼬리 민감 | 꼬리 검정 중요시 |
        | Jarque-Bera | 왜도+첨도 기반 | 대표본 |
        | D'Agostino-Pearson | 왜도+첨도 결합 | n ≥ 20 |
        | 왜도/첨도 직접 평가 | \\|왜도\\|<2, \\|첨도\\|<7 | 구조방정식(SEM) |
        
        **위배 시 대안**: 비모수 검정, 로그변환, Box-Cox 변환, 강건 회귀, 부트스트랩
        """)

    # ========================================
    # 2. 등분산성
    # ========================================
    if "등분산" in test_category or "전체" in test_category:
        st.markdown("## 2️⃣ 등분산성 검정 (Homoscedasticity)")
        st.markdown("**관련 분석**: 회귀분석, ANOVA, t-검정")

        y_var = st.selectbox("종속변수", num_cols, key="homo_y") if "전체" not in test_category else num_cols[0]
        x_vars = st.multiselect("독립변수", [c for c in num_cols if c!=y_var], key="homo_x") if "전체" not in test_category else num_cols[1:3]

        if x_vars:
            import statsmodels.api as sm
            X = df[x_vars].astype(float)
            y = df[y_var].astype(float).dropna()
            X = X.loc[y.index]
            X_c = sm.add_constant(X)
            model = sm.OLS(y, X_c).fit()

            results = homoscedasticity_tests(y, X, model.resid, X_c)
            st.dataframe(pd.DataFrame(results), use_container_width=True)
            all_results.extend(results)

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].scatter(model.fittedvalues, model.resid, alpha=0.5)
            axes[0].axhline(y=0, color='r', linestyle='--')
            axes[0].set_xlabel("Fitted"); axes[0].set_ylabel("Residuals")
            axes[0].set_title("잔차 vs 적합값")

            std_resid = np.sqrt(np.abs(model.resid / model.resid.std()))
            axes[1].scatter(model.fittedvalues, std_resid, alpha=0.5, c='#ff7043')
            axes[1].set_xlabel("Fitted"); axes[1].set_ylabel("√|Std Residuals|")
            axes[1].set_title("Scale-Location Plot")
            plt.tight_layout(); st.pyplot(fig)

            heterosced = any("❌" in r["판정"] for r in results)
            if heterosced:
                recommendations.append("⚠️ 이분산성 존재 → WLS, HC표준오차(robust SE), 로그변환 권장")

        # ANOVA용 Levene 검정
        if cat_cols:
            st.markdown("#### Levene 검정 (집단 간 등분산)")
            g_var = st.selectbox("집단변수", cat_cols, key="levene_g") if "전체" not in test_category else cat_cols[0]
            y_levene = st.selectbox("검정변수", num_cols, key="levene_y") if "전체" not in test_category else num_cols[0]
            groups = [df[df[g_var]==g][y_levene].dropna().values for g in df[g_var].unique()]
            if len(groups) >= 2:
                lev_stat, lev_p = sp_stats.levene(*groups)
                bar_stat, bar_p = sp_stats.bartlett(*groups)
                lev_results = [
                    {"검정":"Levene","통계량":f"{lev_stat:.4f}","p":f"{lev_p:.4f}",
                     "판정":"✅ 등분산" if lev_p>0.05 else "❌ 이분산",
                     "기준":"p > 0.05 → 등분산, 정규성 가정 불필요"},
                    {"검정":"Bartlett","통계량":f"{bar_stat:.4f}","p":f"{bar_p:.4f}",
                     "판정":"✅ 등분산" if bar_p>0.05 else "❌ 이분산",
                     "기준":"p > 0.05 → 등분산, 정규분포 가정 필요"},
                ]
                st.dataframe(pd.DataFrame(lev_results), use_container_width=True)
                all_results.extend(lev_results)
                if lev_p < 0.05:
                    recommendations.append("⚠️ 집단 간 이분산 → Welch ANOVA, Games-Howell 사후검정 권장")

    # ========================================
    # 3. 독립성 / 자기상관
    # ========================================
    if "독립성" in test_category or "전체" in test_category:
        st.markdown("## 3️⃣ 독립성 / 자기상관 검정")
        st.markdown("**관련 분석**: 회귀분석, 시계열분석")

        y_var = st.selectbox("종속변수", num_cols, key="ind_y") if "전체" not in test_category else num_cols[0]
        x_vars = st.multiselect("독립변수", [c for c in num_cols if c!=y_var], key="ind_x") if "전체" not in test_category else num_cols[1:3]

        if x_vars:
            import statsmodels.api as sm
            from statsmodels.stats.stattools import durbin_watson
            from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox

            X_c = sm.add_constant(df[x_vars].astype(float))
            y = df[y_var].astype(float)
            model = sm.OLS(y, X_c).fit()

            dw = durbin_watson(model.resid)
            bg_stat, bg_p, _, _ = acorr_breusch_godfrey(model, nlags=1)
            lb = acorr_ljungbox(model.resid, lags=[1,5,10], return_df=True)

            ind_results = [
                {"검정":"Durbin-Watson","통계량":f"{dw:.4f}","p":"-",
                 "판정":"✅ 독립" if 1.5<dw<2.5 else "❌ 자기상관",
                 "기준":"1.5~2.5 → 독립 (2에 가까울수록 양호)"},
                {"검정":"Breusch-Godfrey (lag=1)","통계량":f"{bg_stat:.4f}","p":f"{bg_p:.4f}",
                 "판정":"✅ 독립" if bg_p>0.05 else "❌ 자기상관",
                 "기준":"p > 0.05 → 자기상관 없음"},
            ]
            for _, row in lb.iterrows():
                ind_results.append({"검정":f"Ljung-Box (lag={int(row.name)})","통계량":f"{row['lb_stat']:.4f}","p":f"{row['lb_pvalue']:.4f}",
                                   "판정":"✅" if row['lb_pvalue']>0.05 else "❌","기준":"p > 0.05"})
            
            st.dataframe(pd.DataFrame(ind_results), use_container_width=True)
            all_results.extend(ind_results)

            if dw < 1.5 or dw > 2.5:
                recommendations.append("⚠️ 자기상관 존재 → GLS, Newey-West SE, ARIMA 고려")

    # ========================================
    # 4. 다중공선성
    # ========================================
    if "다중공선성" in test_category or "전체" in test_category:
        st.markdown("## 4️⃣ 다중공선성 검정 (VIF / Tolerance / CN)")
        st.markdown("**관련 분석**: 다중회귀, 로지스틱 회귀, PROCESS")

        mc_vars = st.multiselect("검정할 독립변수 (2개 이상)", num_cols, default=num_cols[:4], key="mc") if "전체" not in test_category else num_cols[:4]

        if len(mc_vars) >= 2:
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            X = df[mc_vars].astype(float).dropna()

            vif_data = []
            for i, col in enumerate(mc_vars):
                vif = variance_inflation_factor(X.values, i)
                tol = 1 / vif
                vif_data.append({
                    "변수": col, "VIF": round(vif, 3), "Tolerance": round(tol, 3),
                    "판정": "✅ 양호" if vif<5 else ("⚠️ 주의(5~10)" if vif<10 else "❌ 심각(≥10)"),
                })
            st.dataframe(pd.DataFrame(vif_data), use_container_width=True)

            # 상태지수 (Condition Number)
            import statsmodels.api as sm
            X_c = sm.add_constant(X)
            cn = np.linalg.cond(X_c.values)
            st.metric("상태지수 (Condition Number)", f"{cn:.1f}")
            if cn > 30:
                st.warning("⚠️ 상태지수 > 30 → 심각한 다중공선성")
                recommendations.append("⚠️ 다중공선성 → 릿지/라쏘, 변수 제거, PCA 권장")
            elif cn > 15:
                st.info("ℹ️ 상태지수 15~30 → 중간 수준 다중공선성")
            else:
                st.success("✅ 상태지수 양호")

            # 상관행렬
            corr = X.corr()
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
            ax.set_xticks(range(len(mc_vars))); ax.set_xticklabels(mc_vars, rotation=45, ha='right')
            ax.set_yticks(range(len(mc_vars))); ax.set_yticklabels(mc_vars)
            for i in range(len(mc_vars)):
                for j in range(len(mc_vars)):
                    ax.text(j, i, f"{corr.values[i,j]:.2f}", ha='center', va='center', fontsize=9)
            plt.colorbar(im); ax.set_title("상관행렬")
            plt.tight_layout(); st.pyplot(fig)

            st.markdown("""
            | 지표 | 기준 | 의미 |
            |------|------|------|
            | VIF | < 5 양호, 5~10 주의, ≥ 10 심각 | 분산팽창지수 |
            | Tolerance | > 0.2 양호, < 0.1 심각 | 1/VIF |
            | Condition Number | < 15 양호, 15~30 주의, > 30 심각 | 설계행렬 상태 |
            | 상관계수 | |r| > 0.8 주의 | 변수 간 상관 |
            """)

    # ========================================
    # 5. 선형성
    # ========================================
    if "선형성" in test_category or "전체" in test_category:
        st.markdown("## 5️⃣ 선형성 검정 (Linearity)")
        st.markdown("**관련 분석**: 회귀분석, 상관분석")

        y_var = st.selectbox("종속변수", num_cols, key="lin_y") if "전체" not in test_category else num_cols[0]
        x_vars = [c for c in num_cols if c!=y_var][:4]

        import statsmodels.api as sm
        y = df[y_var].astype(float)

        fig, axes = plt.subplots(1, min(len(x_vars),4), figsize=(5*min(len(x_vars),4), 4))
        if len(x_vars) == 1: axes = [axes]
        
        lin_results = []
        for ax, xv in zip(axes, x_vars[:4]):
            x_data = df[xv].astype(float)
            ax.scatter(x_data, y, alpha=0.5, s=15)
            # LOWESS
            try:
                lowess = sm.nonparametric.lowess(y, x_data, frac=0.5)
                ax.plot(lowess[:, 0], lowess[:, 1], 'r-', lw=2, label='LOWESS')
            except: pass
            # 선형 적합
            z = np.polyfit(x_data, y, 1)
            p1 = np.poly1d(z)
            xs = np.linspace(x_data.min(), x_data.max(), 100)
            ax.plot(xs, p1(xs), 'b--', lw=1, label='Linear')
            ax.set_xlabel(xv); ax.set_ylabel(y_var)
            ax.set_title(xv); ax.legend(fontsize=8)

            # Ramsey RESET
            X_c = sm.add_constant(x_data)
            ols = sm.OLS(y, X_c).fit()
            y_hat2 = ols.fittedvalues ** 2
            y_hat3 = ols.fittedvalues ** 3
            X_reset = sm.add_constant(pd.DataFrame({xv: x_data, 'yhat2': y_hat2, 'yhat3': y_hat3}))
            reset_model = sm.OLS(y, X_reset).fit()
            from statsmodels.stats.anova import anova_lm
            try:
                f_test = anova_lm(ols, reset_model)
                reset_p = f_test['Pr(>F)'].iloc[1]
                lin_results.append({"변수": xv, "검정":"Ramsey RESET",
                                   "p":f"{reset_p:.4f}",
                                   "판정":"✅ 선형" if reset_p>0.05 else "❌ 비선형",
                                   "기준":"p > 0.05 → 선형 관계 적절"})
            except:
                lin_results.append({"변수": xv, "검정":"Ramsey RESET","p":"-","판정":"—","기준":""})

        plt.tight_layout(); st.pyplot(fig)
        if lin_results:
            st.dataframe(pd.DataFrame(lin_results), use_container_width=True)

    # ========================================
    # 6. 이상치
    # ========================================
    if "이상치" in test_category or "전체" in test_category:
        st.markdown("## 6️⃣ 이상치 검정 (Outlier Detection)")
        st.markdown("**관련 분석**: 모든 분석 (이상치는 결과를 왜곡)")

        out_vars = st.multiselect("검정할 변수", num_cols, default=num_cols[:3], key="out") if "전체" not in test_category else num_cols[:3]

        for var in out_vars:
            data = df[var].dropna()
            
            # IQR 방법
            Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
            iqr_outliers = ((data < lower) | (data > upper)).sum()
            
            # Z-score
            z_scores = np.abs(sp_stats.zscore(data))
            z_outliers = (z_scores > 3).sum()
            
            # Grubbs test (single outlier)
            n_data = len(data)
            g_stat = (max(abs(data - data.mean())) / data.std())
            t_crit = sp_stats.t.ppf(1 - 0.05/(2*n_data), n_data-2)
            g_crit = (n_data-1)/np.sqrt(n_data) * np.sqrt(t_crit**2 / (n_data-2+t_crit**2))
            grubbs_outlier = g_stat > g_crit

            out_results = [
                {"변수":var,"방법":"IQR (1.5×IQR)","이상치 수":iqr_outliers,"기준":f"< {lower:.2f} 또는 > {upper:.2f}"},
                {"변수":var,"방법":"Z-score (|z|>3)","이상치 수":z_outliers,"기준":"|z-score| > 3"},
                {"변수":var,"방법":"Grubbs","이상치 수":"있음" if grubbs_outlier else "없음",
                 "기준":f"G={g_stat:.3f} {'>' if grubbs_outlier else '<'} {g_crit:.3f}"},
            ]
            st.markdown(f"### {var}")
            st.dataframe(pd.DataFrame(out_results), use_container_width=True)

    # ========================================
    # 7. 표본 적정성 (KMO/Bartlett)
    # ========================================
    if "표본 적정성" in test_category or "전체" in test_category:
        st.markdown("## 7️⃣ 표본 적정성 (요인분석용)")
        st.markdown("**관련 분석**: 요인분석, PCA")

        fa_vars = st.multiselect("변수 (3개 이상)", num_cols, default=num_cols[:4], key="fa") if "전체" not in test_category else num_cols[:4]

        if len(fa_vars) >= 3:
            X = df[fa_vars].astype(float).dropna()
            corr = X.corr().values
            n_var = len(fa_vars)

            # KMO 근사 계산
            corr_inv = np.linalg.pinv(corr)
            partial = -corr_inv / np.sqrt(np.outer(np.diag(corr_inv), np.diag(corr_inv)))
            np.fill_diagonal(partial, 0)
            
            r2_sum = (corr**2).sum() - n_var
            p2_sum = (partial**2).sum()
            kmo = r2_sum / (r2_sum + p2_sum) if (r2_sum + p2_sum) > 0 else 0

            # Bartlett
            n_obs = len(X)
            chi2 = -(n_obs - 1 - (2*n_var+5)/6) * np.log(np.linalg.det(corr) + 1e-10)
            dof = n_var*(n_var-1)/2
            bart_p = 1 - sp_stats.chi2.cdf(chi2, dof)

            kmo_judge = "🟢 우수" if kmo>=0.8 else ("🟡 양호" if kmo>=0.6 else "🔴 부적절")
            
            fa_results = [
                {"검정":"KMO","값":f"{kmo:.4f}","판정":kmo_judge,"기준":"≥0.6 적절, ≥0.8 우수, <0.5 부적절"},
                {"검정":"Bartlett 구형성","값":f"χ²={chi2:.2f}, df={int(dof)}, p={bart_p:.4f}",
                 "판정":"✅ 적합" if bart_p<0.05 else "❌ 부적합",
                 "기준":"p < 0.05 → 요인분석 적합"},
            ]
            st.dataframe(pd.DataFrame(fa_results), use_container_width=True)

    # ========================================
    # 8. ANOVA 가정
    # ========================================
    if "분산분석" in test_category or "전체" in test_category:
        st.markdown("## 8️⃣ 분산분석(ANOVA) 가정 검정")
        
        if cat_cols:
            g_var = cat_cols[0]
            y_var = num_cols[0]
            groups_list = [df[df[g_var]==g][y_var].dropna().values for g in df[g_var].unique()]
            
            anova_assumptions = []
            
            # 정규성 (각 집단)
            for g in df[g_var].unique():
                gdata = df[df[g_var]==g][y_var].dropna()
                if len(gdata) >= 3:
                    sw, sw_p = sp_stats.shapiro(gdata)
                    anova_assumptions.append({"가정":"정규성","집단":g,"검정":"Shapiro-Wilk",
                                            "통계량":f"{sw:.4f}","p":f"{sw_p:.4f}",
                                            "판정":"✅" if sw_p>0.05 else "❌"})
            
            # 등분산
            if len(groups_list) >= 2:
                lev, lev_p = sp_stats.levene(*groups_list)
                anova_assumptions.append({"가정":"등분산성","집단":"전체","검정":"Levene",
                                        "통계량":f"{lev:.4f}","p":f"{lev_p:.4f}",
                                        "판정":"✅" if lev_p>0.05 else "❌"})
            
            st.dataframe(pd.DataFrame(anova_assumptions), use_container_width=True)
            
            non_normal_groups = sum(1 for a in anova_assumptions if a["가정"]=="정규성" and "❌" in a["판정"])
            if non_normal_groups > 0:
                recommendations.append("⚠️ ANOVA 정규성 위배 → Kruskal-Wallis (비모수) 권장")
            if any("등분산" in a["가정"] and "❌" in a["판정"] for a in anova_assumptions):
                recommendations.append("⚠️ ANOVA 등분산 위배 → Welch ANOVA, Games-Howell 사후검정 권장")

    # ========================================
    # 9. 카이제곱 가정
    # ========================================
    if "카이제곱" in test_category or "전체" in test_category:
        st.markdown("## 9️⃣ 카이제곱 검정 가정")
        st.info("""
        **가정 체크리스트:**
        1. ✅ 관측값이 독립적이어야 함
        2. ✅ 각 셀의 기대빈도 ≥ 5 (80% 이상의 셀)
        3. ✅ 기대빈도가 1 미만인 셀이 없어야 함
        4. ⚠️ 위배 시: Fisher 정확검정(2×2), 몬테카를로 시뮬레이션 사용
        """)
        
        if len(cat_cols) >= 2:
            ct = pd.crosstab(df[cat_cols[0]], df[cat_cols[1]])
            chi2, p, dof, expected = sp_stats.chi2_contingency(ct)
            exp_df = pd.DataFrame(expected, index=ct.index, columns=ct.columns).round(1)
            
            cells_below_5 = (expected < 5).sum()
            cells_below_1 = (expected < 1).sum()
            total_cells = expected.size
            pct_below_5 = cells_below_5 / total_cells * 100
            
            chi_results = [
                {"가정":"기대빈도 ≥ 5","결과":f"{cells_below_5}개 셀 미달 ({pct_below_5:.0f}%)",
                 "판정":"✅" if pct_below_5 < 20 else "❌","기준":"80% 이상의 셀이 ≥ 5"},
                {"가정":"기대빈도 ≥ 1","결과":f"{cells_below_1}개 셀 미달",
                 "판정":"✅" if cells_below_1==0 else "❌","기준":"모든 셀 ≥ 1"},
            ]
            st.dataframe(pd.DataFrame(chi_results), use_container_width=True)
            st.markdown("**기대빈도표:**")
            st.dataframe(exp_df, use_container_width=True)

    # ========================================
    # 10. 비모수 필요성
    # ========================================
    if "비모수" in test_category or "전체" in test_category:
        st.markdown("## 🔟 비모수 검정 필요성 판단")
        
        nonparam_guide = []
        for var in num_cols[:5]:
            data = df[var].dropna()
            if len(data) < 3: continue
            sw, sw_p = sp_stats.shapiro(data[:5000])
            n_obs = len(data)
            
            need_nonparam = sw_p < 0.05 and n_obs < 30
            nonparam_guide.append({
                "변수": var, "n": n_obs,
                "정규성 p": f"{sw_p:.4f}",
                "정규성": "✅" if sw_p>0.05 else "❌",
                "대표본(n≥30)": "✅" if n_obs>=30 else "❌",
                "비모수 필요": "⚠️ 필요" if need_nonparam else "✅ 모수 가능",
                "이유": "정규성 위배 + 소표본" if need_nonparam else ("중심극한정리 적용" if n_obs>=30 and sw_p<0.05 else "정규분포")
            })
        st.dataframe(pd.DataFrame(nonparam_guide), use_container_width=True)

        st.markdown("""
        #### 모수 vs 비모수 선택 가이드
        | 상황 | 모수 검정 | 비모수 대안 |
        |------|-----------|-------------|
        | 2집단 평균 비교 | t-검정 | Mann-Whitney U |
        | 대응표본 | 대응 t-검정 | Wilcoxon 부호순위 |
        | 3집단+ 비교 | ANOVA | Kruskal-Wallis |
        | 반복측정 | 반복측정 ANOVA | Friedman |
        | 상관 | Pearson r | Spearman ρ, Kendall τ |
        | 회귀 | OLS | 분위수 회귀, 강건 회귀 |
        """)

    # ========================================
    # 종합 권장사항
    # ========================================
    st.markdown("---")
    st.markdown("## 💡 종합 권장사항")
    if recommendations:
        for rec in recommendations:
            st.markdown(rec)
    else:
        st.success("✅ 주요 가정이 모두 충족되었습니다.")

    # 리포트
    all_df = pd.DataFrame(all_results) if all_results else pd.DataFrame()
    
    violations = [r for r in all_results if "❌" in str(r.get("판정",""))]
    report = f"""[가정 검정 결과 요약]
검정 수행: {len(all_results)}개
충족: {len(all_results)-len(violations)}개
위배: {len(violations)}개

{chr(10).join(recommendations) if recommendations else '모든 가정 충족'}"""
    
    st.text_area("📝 논문용 리포트:", report, height=200)

    if len(all_df) > 0:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
            all_df.to_excel(w, sheet_name="가정검정결과", index=False)
        st.download_button("📥 Excel 다운로드", buf.getvalue(), "가정검정_결과.xlsx")

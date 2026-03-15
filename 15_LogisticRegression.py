import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("📐 기타 회귀모형 (심화)")
st.markdown("""최적화척도법, 일반화선형모형(GLM), 범주형회귀, 더미변수 회귀, 순서회귀,
2단계최소제곱(2SLS), 가중최소제곱(WLS), 분위수회귀, 강건(로버스트)회귀를 지원합니다.""")

np.random.seed(42)
n = 150

# 샘플 데이터
SAMPLE = pd.DataFrame({
    "매출액": np.random.normal(100, 30, n).round(1),
    "광고비": np.random.normal(20, 8, n).round(1),
    "직원수": np.random.randint(5, 50, n),
    "경력평균": np.random.normal(8, 3, n).clip(1).round(1),
    "만족도": np.random.choice([1,2,3,4,5], n),
    "지역": np.random.choice(["서울","부산","대구","광주"], n),
    "업종": np.random.choice(["제조","서비스","IT","유통"], n),
    "기업규모": np.random.choice(["소기업","중기업","대기업"], n),
    "순서등급": np.random.choice([1,2,3,4,5], n),  # ordinal DV
    "이진결과": np.random.choice([0,1], n),
    "건수": np.random.poisson(5, n),
})

reg_type = st.selectbox("회귀 모형", [
    "더미변수 회귀분석",
    "범주형 회귀분석 (CatReg)",
    "최적화척도법 (Optimal Scaling)",
    "일반화선형모형 (GLM)",
    "순서 회귀분석 (Ordinal Regression)",
    "2단계 최소제곱 추정 (2SLS/IV)",
    "가중최소제곱 회귀 (WLS)",
    "분위수 회귀분석 (Quantile Regression)",
    "강건 회귀분석 (Robust Regression)",
])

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
st.caption(f"관측치: {len(df)}개, 변수: {len(df.columns)}개")

all_cols = df.columns.tolist()
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object","category"]).columns.tolist()

# =============================================================
if reg_type == "더미변수 회귀분석":
    st.markdown("### 📐 더미변수를 포함한 회귀분석")
    st.info("💡 범주형 변수를 더미(0/1) 변수로 변환하여 회귀분석에 투입합니다.")

    y_col = st.selectbox("종속변수 (Y, 연속형)", num_cols)
    x_num = st.multiselect("연속형 독립변수", [c for c in num_cols if c!=y_col])
    x_cat = st.multiselect("범주형 독립변수 (더미 변환)", cat_cols)
    
    if not x_num and not x_cat:
        st.warning("독립변수를 선택해 주세요."); st.stop()

    ref_cats = {}
    for c in x_cat:
        cats = df[c].unique().tolist()
        ref_cats[c] = st.selectbox(f"'{c}' 기준범주 (reference)", cats, key=f"ref_{c}")

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm

        X = df[x_num].astype(float).copy() if x_num else pd.DataFrame(index=df.index)
        
        dummy_info = []
        for c in x_cat:
            dummies = pd.get_dummies(df[c], prefix=c, drop_first=False, dtype=float)
            ref_col = f"{c}_{ref_cats[c]}"
            dummies = dummies.drop(columns=[ref_col], errors='ignore')
            X = pd.concat([X, dummies], axis=1)
            dummy_info.append(f"{c}: 기준={ref_cats[c]}, 더미={list(dummies.columns)}")

        y = df[y_col].astype(float)
        X_c = sm.add_constant(X)
        model = sm.OLS(y, X_c).fit()

        st.markdown("### 📊 분석 결과")
        st.text(model.summary().as_text())

        st.markdown("### 📋 더미변수 구성")
        for info in dummy_info:
            st.markdown(f"• {info}")

        coef_df = pd.DataFrame({
            "변수": model.params.index, "B": model.params.round(4),
            "SE": model.bse.round(4), "t": model.tvalues.round(4),
            "p": model.pvalues.round(4),
        })
        st.dataframe(coef_df, use_container_width=True)

        c1,c2,c3 = st.columns(3)
        c1.metric("R²", f"{model.rsquared:.4f}")
        c2.metric("Adj.R²", f"{model.rsquared_adj:.4f}")
        c3.metric("F (p)", f"{model.fvalue:.3f} ({model.f_pvalue:.4f})")

        # 가정 진단
        from statsmodels.stats.diagnostic import het_breuschpagan
        from statsmodels.stats.stattools import durbin_watson
        from scipy import stats as sp_stats

        resid = model.resid
        sw_stat, sw_p = sp_stats.shapiro(resid[:min(len(resid),5000)])
        bp_stat, bp_p, _, _ = het_breuschpagan(resid, X_c)
        dw = durbin_watson(resid)

        st.markdown("### 🔍 가정 진단")
        diag = pd.DataFrame([
            {"가정":"정규성","검정":"Shapiro-Wilk","통계량":f"{sw_stat:.4f}","p":f"{sw_p:.4f}","판정":"✅" if sw_p>0.05 else "❌"},
            {"가정":"등분산성","검정":"Breusch-Pagan","통계량":f"{bp_stat:.4f}","p":f"{bp_p:.4f}","판정":"✅" if bp_p>0.05 else "❌"},
            {"가정":"독립성","검정":"Durbin-Watson","통계량":f"{dw:.4f}","p":"-","판정":"✅" if 1.5<dw<2.5 else "❌"},
        ])
        st.dataframe(diag, use_container_width=True)

        cat_text = ', '.join([f"{c}(기준:{ref_cats[c]})" for c in x_cat])
        report = f"""[분석 방법]
{y_col}에 대해 더미변수 회귀분석을 실시하였다. 범주형 변수 {cat_text}을(를) 더미 코딩하였다.
[결과] R²={model.rsquared:.4f}, Adj.R²={model.rsquared_adj:.4f}, F={model.fvalue:.3f}(p={model.f_pvalue:.4f})
정규성(SW p={sw_p:.4f}), 등분산성(BP p={bp_p:.4f}), 독립성(DW={dw:.4f})"""
        st.text_area("📝 논문용 리포트:", report, height=200)

# =============================================================
elif reg_type == "범주형 회귀분석 (CatReg)":
    st.markdown("### 📐 범주형 회귀분석")
    st.info("💡 범주형+연속형 혼합 독립변수를 모두 수량화하여 회귀에 투입합니다. (SPSS CATREG 대응)")

    y_col = st.selectbox("종속변수", num_cols)
    x_cols = st.multiselect("독립변수 (연속형+범주형)", [c for c in all_cols if c!=y_col])

    if not x_cols:
        st.warning("독립변수를 선택해 주세요."); st.stop()

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm
        from sklearn.preprocessing import LabelEncoder

        X = pd.DataFrame(index=df.index)
        encoding_info = []
        for c in x_cols:
            if df[c].dtype == 'object' or df[c].dtype.name == 'category':
                le = LabelEncoder()
                X[c] = le.fit_transform(df[c]).astype(float)
                encoding_info.append(f"{c}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
            else:
                X[c] = df[c].astype(float)

        y = df[y_col].astype(float)
        X_c = sm.add_constant(X)
        model = sm.OLS(y, X_c).fit()

        st.text(model.summary().as_text())

        if encoding_info:
            st.markdown("### 📋 범주 코딩 정보")
            for info in encoding_info:
                st.markdown(f"• {info}")

        # 중요도 (표준화 계수 기반)
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_std = scaler.fit_transform(X)
        model_std = sm.OLS(y, sm.add_constant(X_std)).fit()
        imp_df = pd.DataFrame({"변수": x_cols, "|β|": np.abs(model_std.params[1:]).round(4),
                               "Pratt 중요도": (np.abs(model_std.params[1:]) *
                                               np.array([np.corrcoef(X[c], y)[0,1] for c in x_cols])).round(4)})
        imp_df = imp_df.sort_values("|β|", ascending=False)
        st.markdown("### 📊 변수 중요도 (표준화)")
        st.dataframe(imp_df, use_container_width=True)

        c1,c2 = st.columns(2)
        c1.metric("R²", f"{model.rsquared:.4f}")
        c2.metric("Adj.R²", f"{model.rsquared_adj:.4f}")

        report = f"""[분석 방법] 범주형 회귀분석(Categorical Regression)을 실시하였다.
[결과] R²={model.rsquared:.4f}, Adj.R²={model.rsquared_adj:.4f}"""
        st.text_area("📝 논문용 리포트:", report, height=150)

# =============================================================
elif reg_type == "최적화척도법 (Optimal Scaling)":
    st.markdown("### 📐 최적화척도법")
    st.info("💡 비선형 변환(최적 척도)을 적용하여 R²를 극대화합니다. (SPSS CATREG Optimal Scaling 대응)")

    y_col = st.selectbox("종속변수", num_cols)
    x_cols = st.multiselect("독립변수", [c for c in all_cols if c!=y_col])

    if not x_cols:
        st.warning("독립변수를 선택해 주세요."); st.stop()

    transform = st.selectbox("변환 방법", ["Spline (비선형)", "Ordinal (단조)", "Nominal (명목)"])

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm
        from sklearn.preprocessing import PolynomialFeatures, LabelEncoder, SplineTransformer

        X = pd.DataFrame(index=df.index)
        for c in x_cols:
            if df[c].dtype == 'object':
                le = LabelEncoder()
                X[c] = le.fit_transform(df[c]).astype(float)
            else:
                X[c] = df[c].astype(float)

        y = df[y_col].astype(float)

        # 원본 OLS
        X_c = sm.add_constant(X)
        model_orig = sm.OLS(y, X_c).fit()

        # 변환 적용
        if "Spline" in transform:
            try:
                spline = SplineTransformer(n_knots=4, degree=3)
                X_trans = pd.DataFrame(spline.fit_transform(X), columns=[f"sp_{i}" for i in range(spline.fit_transform(X).shape[1])])
            except Exception:
                poly = PolynomialFeatures(degree=2, include_bias=False)
                X_trans = pd.DataFrame(poly.fit_transform(X))
        elif "Ordinal" in transform:
            X_trans = X.copy()
            for c in X_trans.columns:
                X_trans[c] = X_trans[c].rank()
        else:
            X_trans = X.copy()

        X_tc = sm.add_constant(X_trans)
        model_trans = sm.OLS(y, X_tc).fit()

        st.markdown("### 📊 모형 비교")
        comp_df = pd.DataFrame({
            "모형": ["원본 (선형)", f"변환 ({transform})"],
            "R²": [round(model_orig.rsquared, 4), round(model_trans.rsquared, 4)],
            "Adj.R²": [round(model_orig.rsquared_adj, 4), round(model_trans.rsquared_adj, 4)],
            "AIC": [round(model_orig.aic, 2), round(model_trans.aic, 2)],
        })
        st.dataframe(comp_df, use_container_width=True)

        improve = model_trans.rsquared - model_orig.rsquared
        st.metric("R² 개선", f"+{improve:.4f}" if improve > 0 else f"{improve:.4f}")

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].scatter(model_orig.fittedvalues, y, alpha=0.5, c='#1976d2')
        axes[0].set_xlabel("Fitted"); axes[0].set_ylabel("Observed")
        axes[0].set_title(f"원본 (R²={model_orig.rsquared:.4f})")
        axes[1].scatter(model_trans.fittedvalues, y, alpha=0.5, c='#388e3c')
        axes[1].set_xlabel("Fitted"); axes[1].set_ylabel("Observed")
        axes[1].set_title(f"변환 (R²={model_trans.rsquared:.4f})")
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법] 최적화척도법(Optimal Scaling, {transform})을 적용하였다.
[결과] 원본 R²={model_orig.rsquared:.4f} → 변환 후 R²={model_trans.rsquared:.4f} (변화: {improve:+.4f})"""
        st.text_area("📝 논문용 리포트:", report, height=150)

# =============================================================
elif reg_type == "일반화선형모형 (GLM)":
    st.markdown("### 📐 일반화선형모형 (Generalized Linear Model)")
    st.info("💡 정규, 이항, 포아송, 감마, 역가우스 등 다양한 분포와 연결함수를 지원합니다.")

    y_col = st.selectbox("종속변수", num_cols)
    x_cols = st.multiselect("독립변수", [c for c in num_cols if c!=y_col],
                            default=[c for c in num_cols if c!=y_col][:3])

    family_name = st.selectbox("분포 (Family)", [
        "정규 (Gaussian) — 연속형 Y",
        "이항 (Binomial) — 이진 Y (0/1)",
        "포아송 (Poisson) — 건수/빈도 Y",
        "감마 (Gamma) — 양수 연속 Y",
        "역가우스 (InverseGaussian) — 양수 연속 Y",
        "음이항 (NegativeBinomial) — 과산포 건수 Y",
    ])

    link_name = st.selectbox("연결함수 (Link)", ["기본값 (자동)", "identity", "log", "logit", "inverse", "probit"])

    if not x_cols:
        st.warning("독립변수를 선택해 주세요."); st.stop()

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm

        X = sm.add_constant(df[x_cols].astype(float))
        y = df[y_col].astype(float)

        # 분포 설정
        if "정규" in family_name:
            family = sm.families.Gaussian()
        elif "이항" in family_name:
            family = sm.families.Binomial()
        elif "포아송" in family_name:
            family = sm.families.Poisson()
        elif "감마" in family_name:
            family = sm.families.Gamma()
        elif "역가우스" in family_name:
            family = sm.families.InverseGaussian()
        elif "음이항" in family_name:
            family = sm.families.NegativeBinomial()

        # 연결함수 재설정
        if link_name != "기본값 (자동)":
            link_map = {"identity": sm.families.links.Identity(),
                       "log": sm.families.links.Log(),
                       "logit": sm.families.links.Logit(),
                       "inverse": sm.families.links.InversePower(),
                       "probit": sm.families.links.Probit()}
            if link_name in link_map:
                family.link = link_map[link_name]

        try:
            model = sm.GLM(y, X, family=family).fit()
            st.markdown("### 📊 GLM 결과")
            st.text(model.summary().as_text())

            coef_df = pd.DataFrame({
                "변수": model.params.index, "B": model.params.round(4),
                "SE": model.bse.round(4), "z": model.tvalues.round(4),
                "p": model.pvalues.round(4),
                "Exp(B)": np.exp(model.params).round(4),
            })
            st.dataframe(coef_df, use_container_width=True)

            c1,c2,c3 = st.columns(3)
            c1.metric("Deviance", f"{model.deviance:.3f}")
            c2.metric("Pearson χ²", f"{model.pearson_chi2:.3f}")
            c3.metric("AIC", f"{model.aic:.2f}")

            # 과산포 검정 (포아송)
            if "포아송" in family_name:
                disp = model.pearson_chi2 / model.df_resid
                st.metric("과산포 계수 (Pearson χ²/df)", f"{disp:.3f}")
                if disp > 1.5:
                    st.warning("⚠️ 과산포 감지 → 음이항(NegativeBinomial) 모형 권장")
                else:
                    st.success("✅ 과산포 없음")

            # 잔차 플롯
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            deviance_resid = model.resid_deviance
            axes[0].scatter(model.fittedvalues, deviance_resid, alpha=0.5)
            axes[0].axhline(y=0, color='r', linestyle='--')
            axes[0].set_xlabel("Fitted"); axes[0].set_ylabel("Deviance Residuals")
            axes[0].set_title("잔차 플롯")
            from scipy import stats as sp_stats
            sp_stats.probplot(deviance_resid, plot=axes[1])
            axes[1].set_title("Q-Q Plot")
            plt.tight_layout(); st.pyplot(fig)

            report = f"""[분석 방법] 일반화선형모형(GLM, {family_name.split('—')[0].strip()})을 적용하였다.
[결과] Deviance={model.deviance:.3f}, AIC={model.aic:.2f}"""
            st.text_area("📝 논문용 리포트:", report, height=150)

        except Exception as e:
            st.error(f"모형 적합 오류: {e}")

# =============================================================
elif reg_type == "순서 회귀분석 (Ordinal Regression)":
    st.markdown("### 📐 순서 회귀분석 (Proportional Odds Model)")
    st.info("💡 순서형 종속변수 (예: 1=매우불만, ..., 5=매우만족)를 분석합니다.")

    y_col = st.selectbox("종속변수 (순서형)", num_cols)
    x_cols = st.multiselect("독립변수", [c for c in num_cols if c!=y_col],
                            default=[c for c in num_cols if c!=y_col][:3])

    if not x_cols:
        st.warning("독립변수를 선택해 주세요."); st.stop()

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report
        from sklearn.preprocessing import StandardScaler
        import statsmodels.api as sm

        X = df[x_cols].astype(float)
        y = df[y_col].astype(int)
        classes = sorted(y.unique())

        st.markdown(f"순서 범주: {classes}")

        # Cumulative logit approach (OvR 근사)
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        lr = LogisticRegression(multi_class='ovr', solver='lbfgs', max_iter=1000)
        lr.fit(X_s, y)

        pred = lr.predict(X_s)
        from sklearn.metrics import accuracy_score, confusion_matrix
        acc = accuracy_score(y, pred)

        st.metric("분류 정확도", f"{acc*100:.1f}%")

        # OLS on ordinal (for coefficient interpretation)
        X_c = sm.add_constant(X)
        ols_model = sm.OLS(y.astype(float), X_c).fit()

        coef_df = pd.DataFrame({
            "변수": ols_model.params.index, "B": ols_model.params.round(4),
            "SE": ols_model.bse.round(4), "t": ols_model.tvalues.round(4),
            "p": ols_model.pvalues.round(4),
        })
        st.markdown("### 📋 순서 회귀 계수 (선형 근사)")
        st.dataframe(coef_df, use_container_width=True)

        # 혼동행렬
        cm = confusion_matrix(y, pred)
        st.markdown("### 📋 혼동행렬")
        st.dataframe(pd.DataFrame(cm, index=[f"실제{c}" for c in classes],
                                  columns=[f"예측{c}" for c in classes]), use_container_width=True)

        # 평행선 검정 (Brant test 근사)
        st.markdown("### 🔍 비례오즈 가정 검정")
        st.info("💡 비례오즈(Proportional Odds) 가정: 각 절단점에서 독립변수의 효과가 동일해야 합니다.")

        brant_results = []
        for j in range(len(classes) - 1):
            y_bin = (y > classes[j]).astype(int)
            m = sm.Logit(y_bin, X_c).fit(disp=0)
            brant_results.append({"절단점": f"{classes[j]}|{classes[min(j+1,len(classes)-1)]}",
                                 **{c: round(m.params.get(c, 0), 4) for c in x_cols}})
        st.dataframe(pd.DataFrame(brant_results), use_container_width=True)
        st.caption("각 절단점에서 계수가 유사하면 비례오즈 가정 충족")

        report = f"""[분석 방법] 순서형 종속변수({y_col})에 대해 순서 회귀분석(Ordinal Regression)을 실시하였다.
[결과] 분류 정확도={acc*100:.1f}%, R²={ols_model.rsquared:.4f}"""
        st.text_area("📝 논문용 리포트:", report, height=150)

# =============================================================
elif reg_type == "2단계 최소제곱 추정 (2SLS/IV)":
    st.markdown("### 📐 2단계 최소제곱 추정 (2SLS / 도구변수법)")
    st.info("💡 내생성 문제가 있을 때 도구변수(Instrumental Variable)를 사용하여 일관된 추정을 합니다.")

    y_col = st.selectbox("종속변수 (Y)", num_cols)
    endog = st.selectbox("내생적 독립변수 (X, 내생성 의심)", [c for c in num_cols if c!=y_col])
    exog = st.multiselect("외생 독립변수 (통제변수)", [c for c in num_cols if c not in [y_col, endog]])
    instruments = st.multiselect("도구변수 (Z)", [c for c in num_cols if c not in [y_col, endog]],
                                 help="내생변수와 상관되지만 종속변수에 직접 영향을 주지 않는 변수")

    if not instruments:
        st.warning("도구변수를 1개 이상 선택해 주세요."); st.stop()

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm

        y = df[y_col].astype(float)
        X_endog = df[[endog]].astype(float)
        X_exog = sm.add_constant(df[exog].astype(float)) if exog else sm.add_constant(pd.DataFrame(index=df.index))
        Z = df[instruments].astype(float)

        # 1단계: 도구변수 → 내생변수
        st.markdown("### 📊 1단계: 도구변수 → 내생변수")
        first_X = sm.add_constant(pd.concat([df[exog].astype(float), Z], axis=1)) if exog else sm.add_constant(Z)
        first_model = sm.OLS(df[endog].astype(float), first_X).fit()
        st.metric("1단계 F통계량", f"{first_model.fvalue:.3f}")
        if first_model.fvalue < 10:
            st.warning("⚠️ 약한 도구변수 문제: F < 10 (Staiger-Stock 기준)")
        else:
            st.success("✅ 도구변수 강도 양호 (F ≥ 10)")

        # 2단계: OLS with predicted values
        fitted_endog = first_model.fittedvalues
        second_vars = {f"{endog}(fitted)": fitted_endog}
        for c in exog:
            second_vars[c] = df[c].astype(float)
        X2 = sm.add_constant(pd.DataFrame(second_vars))
        second_model = sm.OLS(y, X2).fit()

        st.markdown("### 📊 2단계: 2SLS 결과")
        coef_df = pd.DataFrame({
            "변수": second_model.params.index, "B": second_model.params.round(4),
            "SE": second_model.bse.round(4), "t": second_model.tvalues.round(4),
            "p": second_model.pvalues.round(4),
        })
        st.dataframe(coef_df, use_container_width=True)

        # OLS 비교
        ols_vars = {endog: df[endog].astype(float)}
        for c in exog: ols_vars[c] = df[c].astype(float)
        ols_model = sm.OLS(y, sm.add_constant(pd.DataFrame(ols_vars))).fit()

        st.markdown("### 📊 OLS vs 2SLS 비교")
        comp_df = pd.DataFrame({
            "모형": ["OLS", "2SLS"],
            f"{endog} 계수": [round(ols_model.params.get(endog,0),4),
                             round(second_model.params.get(f"{endog}(fitted)",0),4)],
            "R²": [round(ols_model.rsquared,4), round(second_model.rsquared,4)],
        })
        st.dataframe(comp_df, use_container_width=True)

        # Hausman 검정 근사
        diff = second_model.params.get(f"{endog}(fitted)",0) - ols_model.params.get(endog,0)
        st.metric("OLS-2SLS 계수 차이", f"{diff:.4f}")
        st.info("💡 차이가 크면 내생성이 존재하며 2SLS 사용이 적절합니다.")

        report = f"""[분석 방법] {endog}의 내생성을 통제하기 위해 2SLS(도구변수법)를 적용하였다.
도구변수: {', '.join(instruments)}. 1단계 F={first_model.fvalue:.3f}.
[결과] 2SLS {endog} 계수: B={second_model.params.get(f'{endog}(fitted)',0):.4f}
OLS {endog} 계수: B={ols_model.params.get(endog,0):.4f}"""
        st.text_area("📝 논문용 리포트:", report, height=200)

# =============================================================
elif reg_type == "가중최소제곱 회귀 (WLS)":
    st.markdown("### 📐 가중최소제곱 회귀 (WLS)")
    st.info("💡 이분산성이 존재할 때 가중치를 적용하여 효율적 추정을 합니다.")

    y_col = st.selectbox("종속변수", num_cols)
    x_cols = st.multiselect("독립변수", [c for c in num_cols if c!=y_col],
                            default=[c for c in num_cols if c!=y_col][:3])

    weight_method = st.selectbox("가중치 방법", [
        "잔차 역수 (1/|e²|) — 자동 추정",
        "특정 변수 기반",
        "분산 함수 추정 (FGLS)",
    ])

    if not x_cols:
        st.warning("독립변수를 선택해 주세요."); st.stop()

    weight_var = None
    if "특정 변수" in weight_method:
        weight_var = st.selectbox("가중치 변수 (분산에 비례하는 변수)", num_cols)

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm
        from statsmodels.stats.diagnostic import het_breuschpagan

        X = df[x_cols].astype(float)
        y = df[y_col].astype(float)
        X_c = sm.add_constant(X)

        # OLS 먼저
        ols_model = sm.OLS(y, X_c).fit()

        # 이분산 검정
        bp_stat, bp_p, _, _ = het_breuschpagan(ols_model.resid, X_c)
        st.metric("Breusch-Pagan 검정 p", f"{bp_p:.4f}")
        if bp_p < 0.05:
            st.warning("⚠️ 이분산성 존재 → WLS 적용이 적절합니다")
        else:
            st.info("ℹ️ 이분산성 미검출 — OLS도 유효할 수 있습니다")

        # 가중치
        if "잔차" in weight_method:
            weights = 1.0 / (ols_model.resid ** 2 + 0.001)
        elif "특정 변수" in weight_method and weight_var:
            weights = 1.0 / (df[weight_var].astype(float).abs() + 0.001)
        else:  # FGLS
            log_sq_resid = np.log(ols_model.resid ** 2 + 0.001)
            var_model = sm.OLS(log_sq_resid, X_c).fit()
            weights = 1.0 / np.exp(var_model.fittedvalues)

        wls_model = sm.WLS(y, X_c, weights=weights).fit()

        st.markdown("### 📊 OLS vs WLS 비교")
        comp = pd.DataFrame({
            "변수": ols_model.params.index,
            "OLS B": ols_model.params.round(4),
            "OLS SE": ols_model.bse.round(4),
            "WLS B": wls_model.params.round(4),
            "WLS SE": wls_model.bse.round(4),
        })
        st.dataframe(comp, use_container_width=True)

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("OLS R²", f"{ols_model.rsquared:.4f}")
        c2.metric("WLS R²", f"{wls_model.rsquared:.4f}")
        c3.metric("OLS AIC", f"{ols_model.aic:.1f}")
        c4.metric("WLS AIC", f"{wls_model.aic:.1f}")

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].scatter(ols_model.fittedvalues, ols_model.resid, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_title("OLS 잔차"); axes[0].set_xlabel("Fitted"); axes[0].set_ylabel("Residuals")
        axes[1].scatter(wls_model.fittedvalues, wls_model.resid, alpha=0.5, c='green')
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_title("WLS 잔차"); axes[1].set_xlabel("Fitted"); axes[1].set_ylabel("Residuals")
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법] 이분산성(BP p={bp_p:.4f})을 보정하기 위해 가중최소제곱(WLS, {weight_method})을 적용하였다.
[결과] OLS R²={ols_model.rsquared:.4f}, WLS R²={wls_model.rsquared:.4f}"""
        st.text_area("📝 논문용 리포트:", report, height=150)

# =============================================================
elif reg_type == "분위수 회귀분석 (Quantile Regression)":
    st.markdown("### 📐 분위수 회귀분석")
    st.info("💡 조건부 분포의 특정 분위수(중앙값, 25%, 75% 등)에서의 관계를 분석합니다. 이상치에 강건합니다.")

    y_col = st.selectbox("종속변수", num_cols)
    x_cols = st.multiselect("독립변수", [c for c in num_cols if c!=y_col],
                            default=[c for c in num_cols if c!=y_col][:3])

    quantiles = st.multiselect("분석할 분위수", [0.10, 0.25, 0.50, 0.75, 0.90],
                               default=[0.25, 0.50, 0.75])

    if not x_cols or not quantiles:
        st.warning("독립변수와 분위수를 선택해 주세요."); st.stop()

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm

        X = df[x_cols].astype(float)
        y = df[y_col].astype(float)
        X_c = sm.add_constant(X)

        # OLS for comparison
        ols_model = sm.OLS(y, X_c).fit()

        all_results = []
        qr_models = {}

        for q in sorted(quantiles):
            qr = sm.QuantReg(y, X_c).fit(q=q, max_iter=1000)
            qr_models[q] = qr
            for var in qr.params.index:
                all_results.append({
                    "분위수": f"Q{int(q*100)}",
                    "변수": var,
                    "B": round(qr.params[var], 4),
                    "SE": round(qr.bse[var], 4),
                    "t": round(qr.tvalues[var], 4),
                    "p": round(qr.pvalues[var], 4),
                })

        st.markdown("### 📊 분위수별 회귀계수")
        res_df = pd.DataFrame(all_results)
        st.dataframe(res_df, use_container_width=True)

        # OLS vs 분위수 비교
        st.markdown("### 📊 OLS vs 분위수 회귀 계수 비교")
        for var in x_cols:
            comp_data = [{"분위수": "OLS", "B": round(ols_model.params[var], 4)}]
            for q in sorted(quantiles):
                comp_data.append({"분위수": f"Q{int(q*100)}", "B": round(qr_models[q].params[var], 4)})
            st.markdown(f"**{var}**")
            st.dataframe(pd.DataFrame(comp_data), use_container_width=True)

        # 분위수별 계수 변화 플롯
        fig, axes = plt.subplots(1, len(x_cols), figsize=(5*len(x_cols), 4))
        if len(x_cols) == 1: axes = [axes]
        for ax, var in zip(axes, x_cols):
            qs = sorted(quantiles)
            coefs = [qr_models[q].params[var] for q in qs]
            ci_lo = [qr_models[q].conf_int().loc[var, 0] for q in qs]
            ci_hi = [qr_models[q].conf_int().loc[var, 1] for q in qs]
            ax.plot(qs, coefs, 'bo-', lw=2)
            ax.fill_between(qs, ci_lo, ci_hi, alpha=0.2)
            ax.axhline(y=ols_model.params[var], color='r', linestyle='--', label='OLS')
            ax.set_xlabel("분위수"); ax.set_ylabel("계수")
            ax.set_title(var); ax.legend()
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법] {y_col}의 조건부 분포를 분석하기 위해 분위수 회귀분석을 실시하였다.
분석 분위수: {', '.join([f'Q{int(q*100)}' for q in sorted(quantiles)])}
[결과] OLS 대비 분위수별 계수 변동이 {'크게' if max(abs(qr_models[0.5].params[x_cols[0]] - ols_model.params[x_cols[0]]) for q in [0.5]) > 0.5 else '다소'} 나타났다."""
        st.text_area("📝 논문용 리포트:", report, height=200)

# =============================================================
elif reg_type == "강건 회귀분석 (Robust Regression)":
    st.markdown("### 📐 강건 회귀분석 (Robust Regression)")
    st.info("💡 이상치의 영향을 줄이는 여러 강건 추정법을 비교합니다.")

    y_col = st.selectbox("종속변수", num_cols)
    x_cols = st.multiselect("독립변수", [c for c in num_cols if c!=y_col],
                            default=[c for c in num_cols if c!=y_col][:3])

    robust_method = st.selectbox("강건 추정법", [
        "Huber's T — 부드러운 하향가중",
        "Tukey's Biweight — 극단 이상치 완전 제거",
        "Andrew's Wave",
        "LMS (Least Median of Squares) — 고장점 추정",
        "모든 방법 비교",
    ])

    if not x_cols:
        st.warning("독립변수를 선택해 주세요."); st.stop()

    if st.button("🚀 분석 실행", type="primary", use_container_width=True):
        import statsmodels.api as sm

        X = df[x_cols].astype(float)
        y = df[y_col].astype(float)
        X_c = sm.add_constant(X)

        ols_model = sm.OLS(y, X_c).fit()

        norms = {
            "Huber's T": sm.robust.norms.HuberT(),
            "Tukey's Biweight": sm.robust.norms.TukeyBiweight(),
            "Andrew's Wave": sm.robust.norms.AndrewWave(),
        }

        if "모든 방법" in robust_method:
            methods_to_run = norms
        else:
            key = robust_method.split(" — ")[0]
            methods_to_run = {k: v for k, v in norms.items() if key in k}

        results_all = [{"방법": "OLS", **{var: round(ols_model.params[var], 4) for var in ols_model.params.index},
                        "R²": round(ols_model.rsquared, 4)}]

        for name, norm in methods_to_run.items():
            try:
                rlm = sm.RLM(y, X_c, M=norm).fit()
                row = {"방법": name}
                for var in rlm.params.index:
                    row[var] = round(rlm.params[var], 4)
                results_all.append(row)
            except Exception:
                pass

        st.markdown("### 📊 OLS vs 강건 회귀 계수 비교")
        st.dataframe(pd.DataFrame(results_all), use_container_width=True)

        # 이상치 탐지
        st.markdown("### 🔍 이상치 탐지")
        from statsmodels.stats.outliers_influence import OLSInfluence
        influence = OLSInfluence(ols_model)
        cooks_d = influence.cooks_distance[0]
        leverage = influence.hat_matrix_diag
        std_resid = influence.resid_studentized_internal

        outlier_df = pd.DataFrame({
            "관측치": range(len(df)),
            "Cook's D": np.round(cooks_d, 4),
            "레버리지": np.round(leverage, 4),
            "표준화잔차": np.round(std_resid, 4),
            "이상치": ["⚠️" if cd > 4/len(df) or abs(sr) > 3 else "" for cd, sr in zip(cooks_d, std_resid)]
        })
        outliers = outlier_df[outlier_df["이상치"]=="⚠️"]
        st.metric("이상치 수", f"{len(outliers)}개 / {len(df)}개")
        if len(outliers) > 0:
            st.dataframe(outliers, use_container_width=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].stem(range(len(cooks_d)), cooks_d, markerfmt='o', basefmt='k-')
        axes[0].axhline(y=4/len(df), color='r', linestyle='--', label=f"기준={4/len(df):.4f}")
        axes[0].set_xlabel("관측치"); axes[0].set_ylabel("Cook's Distance")
        axes[0].set_title("Cook's Distance"); axes[0].legend()

        axes[1].scatter(leverage, std_resid, alpha=0.5)
        axes[1].axhline(y=3, color='r', linestyle='--', alpha=0.5)
        axes[1].axhline(y=-3, color='r', linestyle='--', alpha=0.5)
        axes[1].set_xlabel("Leverage"); axes[1].set_ylabel("Studentized Residuals")
        axes[1].set_title("Influence Plot")
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법] 이상치의 영향을 통제하기 위해 강건 회귀분석을 실시하였다.
이상치: {len(outliers)}개 탐지(Cook's D 기준).
[결과] OLS 대비 강건 추정치의 변동 정도로 이상치 영향을 평가하였다."""
        st.text_area("📝 논문용 리포트:", report, height=150)

# ===== 공통 다운로드 =====
st.markdown("---")
st.markdown("""
### 📚 회귀 모형 선택 가이드
| 상황 | 권장 모형 |
|------|-----------|
| 기본 분석 | OLS |
| 범주형 독립변수 | 더미변수 회귀, 범주형 회귀 |
| 비선형 관계 | 최적화척도법, 다항 회귀 |
| 이진/건수 종속변수 | GLM (이항/포아송) |
| 순서형 종속변수 | 순서 회귀 |
| 내생성 문제 | 2SLS (도구변수법) |
| 이분산성 | WLS, HC 표준오차 |
| 이상치 | 강건 회귀 (Huber/Tukey) |
| 분포 꼬리 분석 | 분위수 회귀 |
| 다중공선성 | 릿지/라쏘 (13번 모듈) |
""")

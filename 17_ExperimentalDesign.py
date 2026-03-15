import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("🤖 통계적 머신러닝 분석")
st.markdown("다양한 머신러닝 모형을 비교하고, 교차검증 기반 성능을 평가합니다.")

SAMPLE_CLS = pd.DataFrame({
    "이탈여부": [0,0,0,1,1,0,1,1,0,1,1,0,1,0,1,0,1,0,1,1,0,0,1,1,0,1,0,1,1,0,
                0,0,1,1,0,1,0,0,1,1,0,1,0,1,0,1,0,1,1,0],
    "이용기간": [24,36,12,3,6,30,2,4,18,8,5,20,1,15,7,28,3,22,2,6,32,14,4,5,26,8,16,3,2,38,
               20,34,5,4,28,3,24,18,6,2,30,7,12,5,22,4,26,3,8,36],
    "월이용액": [50,80,40,20,25,70,15,18,55,30,22,60,10,45,28,75,12,65,8,24,85,42,16,20,68,32,48,14,9,90,
               58,82,22,18,72,13,54,46,26,10,78,28,38,20,62,16,74,11,30,88],
    "불만건수": [0,1,2,5,4,0,6,5,1,3,4,1,8,2,4,0,7,1,9,5,0,2,6,5,0,3,1,7,8,0,
               1,0,4,5,0,6,1,2,4,7,0,3,2,5,1,6,0,8,4,0],
    "나이": [35,42,28,55,48,38,60,52,30,45,50,33,62,36,47,32,58,34,63,49,40,29,56,51,37,44,31,57,61,39,
            36,43,50,53,35,59,33,41,46,64,38,47,30,52,34,55,37,60,48,42],
})

SAMPLE_REG = pd.DataFrame({
    "매출액": np.random.RandomState(42).normal(100, 30, 50).round(1),
    "광고비": np.random.RandomState(42).normal(20, 8, 50).round(1),
    "직원수": np.random.RandomState(42).randint(5, 30, 50),
    "경력평균": np.random.RandomState(42).normal(8, 3, 50).round(1),
    "만족도": np.random.RandomState(42).uniform(2, 5, 50).round(1),
})

task = st.selectbox("분석 유형", ["분류 (Classification)", "회귀 (Regression)"])

if task == "분류 (Classification)":
    default_df = SAMPLE_CLS
else:
    default_df = SAMPLE_REG

opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
if opt == "샘플":
    df = default_df.copy()
else:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f:
        df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else:
        st.stop()

st.dataframe(df, use_container_width=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
y_col = st.selectbox("종속변수", num_cols)
x_cols = st.multiselect("독립변수", [c for c in num_cols if c != y_col],
                        default=[c for c in num_cols if c != y_col])

if not x_cols:
    st.warning("독립변수를 선택해 주세요.")
    st.stop()

# 모형 선택
if task == "분류 (Classification)":
    models_available = [
        "로지스틱 회귀",
        "결정 트리 (Decision Tree)",
        "랜덤 포레스트 (Random Forest)",
        "그래디언트 부스팅 (Gradient Boosting)",
        "서포트 벡터 머신 (SVM)",
        "K-최근접 이웃 (KNN)",
        "나이브 베이즈 (Naive Bayes)",
        "⚡ 전체 모형 비교",
    ]
else:
    models_available = [
        "선형 회귀",
        "릿지 회귀 (Ridge)",
        "라쏘 회귀 (Lasso)",
        "결정 트리 회귀",
        "랜덤 포레스트 회귀",
        "그래디언트 부스팅 회귀",
        "SVR (Support Vector Regression)",
        "KNN 회귀",
        "⚡ 전체 모형 비교",
    ]

selected_model = st.selectbox("모형 선택", models_available)
test_ratio = st.slider("테스트 데이터 비율", 0.1, 0.5, 0.3, 0.05)
cv_folds = st.slider("교차검증 Fold 수", 2, 10, 5)

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 confusion_matrix, classification_report,
                                 mean_squared_error, r2_score, mean_absolute_error)

    X = df[x_cols].astype(float)
    y = df[y_col].astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_ratio, random_state=42)

    def get_models_cls():
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.svm import SVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.naive_bayes import GaussianNB
        return {
            "로지스틱 회귀": LogisticRegression(max_iter=1000),
            "결정 트리": DecisionTreeClassifier(random_state=42),
            "랜덤 포레스트": RandomForestClassifier(n_estimators=100, random_state=42),
            "그래디언트 부스팅": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "SVM": SVC(probability=True, random_state=42),
            "KNN": KNeighborsClassifier(),
            "나이브 베이즈": GaussianNB(),
        }

    def get_models_reg():
        from sklearn.linear_model import LinearRegression, Ridge, Lasso
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.svm import SVR
        from sklearn.neighbors import KNeighborsRegressor
        return {
            "선형 회귀": LinearRegression(),
            "릿지 회귀": Ridge(alpha=1.0),
            "라쏘 회귀": Lasso(alpha=1.0),
            "결정 트리 회귀": DecisionTreeRegressor(random_state=42),
            "랜덤 포레스트 회귀": RandomForestRegressor(n_estimators=100, random_state=42),
            "그래디언트 부스팅 회귀": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "SVR": SVR(),
            "KNN 회귀": KNeighborsRegressor(),
        }

    compare_all = "전체 모형 비교" in selected_model

    if task == "분류 (Classification)":
        all_models = get_models_cls()
        if compare_all:
            models_to_run = all_models
        else:
            key = selected_model.split(" (")[0].replace("⚡ ", "")
            models_to_run = {k: v for k, v in all_models.items() if key in k or k in selected_model}
            if not models_to_run:
                models_to_run = {list(all_models.keys())[0]: list(all_models.values())[0]}

        results = []
        for name, mdl in models_to_run.items():
            mdl.fit(X_train, y_train)
            pred = mdl.predict(X_test)
            cv = cross_val_score(mdl, X_scaled, y, cv=cv_folds, scoring='accuracy')
            results.append({
                "모형": name,
                "정확도": accuracy_score(y_test, pred),
                "정밀도": precision_score(y_test, pred, average='weighted', zero_division=0),
                "재현율": recall_score(y_test, pred, average='weighted', zero_division=0),
                "F1": f1_score(y_test, pred, average='weighted', zero_division=0),
                f"CV 정확도({cv_folds}-fold)": cv.mean(),
                "CV 표준편차": cv.std(),
                "_model": mdl, "_pred": pred,
            })

        res_df = pd.DataFrame(results).drop(columns=["_model","_pred"])
        for c in res_df.columns[1:]:
            res_df[c] = res_df[c].round(4)

        st.markdown("### 📊 모형 성능 비교")
        st.dataframe(res_df.style.highlight_max(axis=0, subset=res_df.columns[1:5], color='#c8e6c9'),
                     use_container_width=True)

        # 최고 모형
        best = res_df.sort_values(f"CV 정확도({cv_folds}-fold)", ascending=False).iloc[0]
        st.success(f"🏆 최고 모형: **{best['모형']}** (CV 정확도: {best[f'CV 정확도({cv_folds}-fold)']:.4f})")

        # 차트
        fig, ax = plt.subplots(figsize=(10, 5))
        x_pos = np.arange(len(results))
        ax.bar(x_pos, [r[f"CV 정확도({cv_folds}-fold)"] for r in results], color='#42a5f5',
               yerr=[r["CV 표준편차"] for r in results], capsize=5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([r["모형"] for r in results], rotation=30, ha='right', fontsize=9)
        ax.set_ylabel("CV Accuracy"); ax.set_title("모형별 교차검증 정확도")
        ax.set_ylim(0, 1)
        plt.tight_layout(); st.pyplot(fig)

        # 혼동행렬 (최고 모형)
        best_idx = res_df[f"CV 정확도({cv_folds}-fold)"].idxmax()
        best_pred = results[best_idx]["_pred"]
        cm = confusion_matrix(y_test, best_pred)
        st.markdown(f"### 📋 혼동행렬 ({best['모형']})")
        st.dataframe(pd.DataFrame(cm), use_container_width=True)

        # 변수 중요도 (트리 기반)
        best_mdl = results[best_idx]["_model"]
        if hasattr(best_mdl, 'feature_importances_'):
            st.markdown("### 📊 변수 중요도")
            imp_df = pd.DataFrame({"변수": x_cols, "중요도": best_mdl.feature_importances_}).sort_values("중요도", ascending=False)
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            ax2.barh(imp_df["변수"], imp_df["중요도"], color='#66bb6a')
            ax2.set_xlabel("Importance"); ax2.set_title("Feature Importance")
            plt.tight_layout(); st.pyplot(fig2)
            st.dataframe(imp_df.round(4), use_container_width=True)

    else:  # 회귀
        all_models = get_models_reg()
        if compare_all:
            models_to_run = all_models
        else:
            key = selected_model.split(" (")[0].replace("⚡ ", "")
            models_to_run = {k: v for k, v in all_models.items() if key in k or k in selected_model}
            if not models_to_run:
                models_to_run = {list(all_models.keys())[0]: list(all_models.values())[0]}

        results = []
        for name, mdl in models_to_run.items():
            mdl.fit(X_train, y_train)
            pred = mdl.predict(X_test)
            cv = cross_val_score(mdl, X_scaled, y, cv=cv_folds, scoring='r2')
            results.append({
                "모형": name,
                "R²": r2_score(y_test, pred),
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                f"CV R²({cv_folds}-fold)": cv.mean(),
                "CV 표준편차": cv.std(),
                "_model": mdl,
            })

        res_df = pd.DataFrame(results).drop(columns=["_model"])
        for c in res_df.columns[1:]:
            res_df[c] = res_df[c].round(4)

        st.markdown("### 📊 모형 성능 비교")
        st.dataframe(res_df.style.highlight_max(axis=0, subset=[f"CV R²({cv_folds}-fold)"], color='#c8e6c9')
                     .highlight_min(axis=0, subset=["RMSE","MAE"], color='#c8e6c9'),
                     use_container_width=True)

        best = res_df.sort_values(f"CV R²({cv_folds}-fold)", ascending=False).iloc[0]
        st.success(f"🏆 최고 모형: **{best['모형']}** (CV R²: {best[f'CV R²({cv_folds}-fold)']:.4f})")

        fig, ax = plt.subplots(figsize=(10, 5))
        x_pos = np.arange(len(results))
        ax.bar(x_pos, [r[f"CV R²({cv_folds}-fold)"] for r in results], color='#42a5f5',
               yerr=[r["CV 표준편차"] for r in results], capsize=5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([r["모형"] for r in results], rotation=30, ha='right', fontsize=9)
        ax.set_ylabel("CV R²"); ax.set_title("모형별 교차검증 R²")
        plt.tight_layout(); st.pyplot(fig)

    # 논문용 리포트
    st.markdown("---")
    model_names = ', '.join([r["모형"] for r in results])
    report = f"""[분석 방법]
{y_col}을(를) 예측하기 위해 {model_names} 등 {len(results)}개 머신러닝 모형을 비교 분석하였다.
데이터는 학습({(1-test_ratio)*100:.0f}%):테스트({test_ratio*100:.0f}%)로 분할하고, {cv_folds}-fold 교차검증을 실시하였다.
독립변수: {', '.join(x_cols)}

[분석 결과]
최고 성능 모형은 {best['모형']}으로, CV 기준 {'정확도' if '분류' in task else 'R²'}={best.iloc[5]:.4f}이었다."""

    st.text_area("📝 논문용 리포트:", report, height=200)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        res_df.to_excel(w, sheet_name="모형비교", index=False)
    st.download_button("📥 Excel 다운로드", buf.getvalue(), "머신러닝_결과.xlsx")

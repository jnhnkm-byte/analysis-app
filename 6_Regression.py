import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import linprog
import io

st.title("📈 DEA (자료포락분석)")
st.markdown("의사결정단위(DMU)의 상대적 효율성을 측정합니다.")

# --- 샘플 데이터 ---
SAMPLE_DATA = pd.DataFrame({
    "DMU": ["지점A", "지점B", "지점C", "지점D", "지점E", "지점F"],
    "직원수": [10, 20, 30, 15, 25, 18],
    "운영비용": [100, 200, 250, 150, 300, 180],
    "매출액": [500, 800, 900, 600, 750, 700],
    "고객수": [50, 90, 100, 55, 80, 75],
})

# --- 데이터 입력 ---
st.markdown("### 1️⃣ 데이터 준비")
data_option = st.radio("데이터 선택", ["샘플 데이터 사용", "파일 업로드 (CSV/Excel)"], horizontal=True)

if data_option == "샘플 데이터 사용":
    df = SAMPLE_DATA.copy()
    st.info("샘플 데이터: 6개 지점의 효율성 비교")
else:
    uploaded = st.file_uploader("CSV 또는 Excel 파일 업로드", type=["csv", "xlsx"])
    if uploaded:
        df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
    else:
        st.warning("파일을 업로드해 주세요. 첫 번째 열은 DMU 이름, 나머지는 투입/산출 변수입니다.")
        st.stop()

st.dataframe(df, use_container_width=True)

# --- 변수 설정 ---
st.markdown("### 2️⃣ 변수 설정")
cols = [c for c in df.columns if c != df.columns[0]]
col1, col2 = st.columns(2)
with col1:
    inputs = st.multiselect("투입(Input) 변수", cols, default=[c for c in cols[:2]])
with col2:
    remaining = [c for c in cols if c not in inputs]
    outputs = st.multiselect("산출(Output) 변수", remaining, default=remaining)

if not inputs or not outputs:
    st.warning("투입 변수와 산출 변수를 각각 1개 이상 선택해 주세요.")
    st.stop()

# --- 모델 선택 ---
st.markdown("### 3️⃣ 모델 설정")
col1, col2 = st.columns(2)
with col1:
    model_type = st.selectbox("DEA 모델", ["CCR (규모수익불변)", "BCC (규모수익가변)"])
with col2:
    orientation = st.selectbox("지향", ["투입지향 (Input-oriented)", "산출지향 (Output-oriented)"])

is_bcc = "BCC" in model_type
is_input = "투입" in orientation

# --- DEA 계산 ---
def solve_dea(df, inputs, outputs, is_bcc, is_input):
    dmu_names = df.iloc[:, 0].values
    X = df[inputs].values.astype(float)
    Y = df[outputs].values.astype(float)
    n = len(dmu_names)
    m = len(inputs)
    s = len(outputs)
    
    results = []
    
    for k in range(n):
        if is_input:
            # 투입지향: min theta
            # theta - 0*lambda >= 0  (theta is variable)
            # X*lambda <= theta*X_k  → X*lambda - theta*X_k <= 0
            # Y*lambda >= Y_k       → -Y*lambda <= -Y_k
            
            # Variables: [theta, lambda_1, ..., lambda_n]
            c = np.zeros(1 + n)
            c[0] = 1  # minimize theta
            
            # Input constraints: -theta*x_k + X'*lambda <= 0
            A_ub = []
            b_ub = []
            for i in range(m):
                row = np.zeros(1 + n)
                row[0] = -X[k, i]
                for j in range(n):
                    row[1 + j] = X[j, i]
                A_ub.append(row)
                b_ub.append(0)
            
            # Output constraints: -Y'*lambda <= -Y_k
            for r in range(s):
                row = np.zeros(1 + n)
                for j in range(n):
                    row[1 + j] = -Y[j, r]
                A_ub.append(row)
                b_ub.append(-Y[k, r])
            
            A_eq = None
            b_eq = None
            if is_bcc:
                eq_row = np.zeros(1 + n)
                eq_row[1:] = 1
                A_eq = [eq_row]
                b_eq = [1]
            
            bounds = [(0, None)] + [(0, None)] * n
            
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
            
            if res.success:
                theta = res.x[0]
                lambdas = res.x[1:]
            else:
                theta = np.nan
                lambdas = np.zeros(n)
        else:
            # 산출지향: max phi → min -phi
            c = np.zeros(1 + n)
            c[0] = -1  # maximize phi (minimize -phi)
            
            A_ub = []
            b_ub = []
            # Input constraints: X'*lambda <= X_k
            for i in range(m):
                row = np.zeros(1 + n)
                for j in range(n):
                    row[1 + j] = X[j, i]
                A_ub.append(row)
                b_ub.append(X[k, i])
            
            # Output constraints: -phi*Y_k + Y'*lambda >= 0 → phi*Y_k - Y'*lambda <= 0
            for r in range(s):
                row = np.zeros(1 + n)
                row[0] = Y[k, r]
                for j in range(n):
                    row[1 + j] = -Y[j, r]
                A_ub.append(row)
                b_ub.append(0)
            
            A_eq = None
            b_eq = None
            if is_bcc:
                eq_row = np.zeros(1 + n)
                eq_row[1:] = 1
                A_eq = [eq_row]
                b_eq = [1]
            
            bounds = [(1, None)] + [(0, None)] * n
            
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')
            
            if res.success:
                theta = 1.0 / res.x[0] if res.x[0] != 0 else np.nan
                lambdas = res.x[1:]
            else:
                theta = np.nan
                lambdas = np.zeros(n)
        
        efficient = "✅ 효율적" if (not np.isnan(theta) and abs(theta - 1.0) < 1e-6) else "❌ 비효율적"
        ref_dmus = [dmu_names[j] for j in range(n) if lambdas[j] > 1e-6 and j != k]
        
        results.append({
            "DMU": dmu_names[k],
            "효율성 점수": round(theta, 4) if not np.isnan(theta) else "계산 불가",
            "판정": efficient,
            "벤치마킹 대상": ", ".join(ref_dmus) if ref_dmus else "-"
        })
    
    return pd.DataFrame(results)

# --- 실행 ---
if st.button("🚀 DEA 분석 실행", type="primary", use_container_width=True):
    with st.spinner("분석 중..."):
        result_df = solve_dea(df, inputs, outputs, is_bcc, is_input)
    
    st.markdown("### 📊 분석 결과")
    st.dataframe(result_df, use_container_width=True)
    
    # 효율성 차트
    st.markdown("### 📉 효율성 점수 비교")
    chart_df = result_df[result_df["효율성 점수"] != "계산 불가"].copy()
    chart_df["효율성 점수"] = chart_df["효율성 점수"].astype(float)
    st.bar_chart(chart_df.set_index("DMU")["효율성 점수"])
    
    # 요약
    valid_scores = chart_df["효율성 점수"].values
    efficient_count = sum(1 for s in valid_scores if abs(s - 1.0) < 1e-6)
    st.markdown(f"""
    **요약:**
    - 분석 대상: **{len(result_df)}개** DMU
    - 효율적 DMU: **{efficient_count}개**
    - 비효율적 DMU: **{len(result_df) - efficient_count}개**
    - 평균 효율성: **{np.mean(valid_scores):.4f}**
    """)
    
    # 다운로드
    buffer = io.BytesIO()
    result_df.to_excel(buffer, index=False, engine="xlsxwriter")
    st.download_button("📥 결과 다운로드 (Excel)", buffer.getvalue(),
                       file_name="DEA_결과.xlsx", mime="application/vnd.ms-excel")

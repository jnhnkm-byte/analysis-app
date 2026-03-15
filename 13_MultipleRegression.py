import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import io
import json
import tempfile

st.title("🕸️ SNA (사회네트워크분석)")
st.markdown("네트워크 구조를 분석하고 핵심 노드를 식별합니다.")

# --- 한글 폰트 설정 ---
plt.rcParams['font.family'] = ['DejaVu Sans']

# --- 샘플 데이터 ---
SAMPLE_EDGES = pd.DataFrame({
    "Source": ["김대표", "김대표", "김대표", "이사장", "이사장", "박교수", "박교수", "최연구", "정기획", "정기획", "한마케", "한마케", "윤개발", "윤개발", "송디자"],
    "Target": ["이사장", "박교수", "정기획", "박교수", "최연구", "최연구", "한마케", "윤개발", "한마케", "송디자", "윤개발", "송디자", "송디자", "강분석", "강분석"],
    "Weight": [5, 3, 4, 2, 3, 4, 2, 3, 5, 2, 3, 4, 2, 1, 1]
})

# --- 데이터 입력 ---
st.markdown("### 1️⃣ 데이터 준비")
st.markdown("엣지리스트: Source(출발), Target(도착) 열이 필요합니다. Weight 열은 선택사항입니다.")

data_option = st.radio("데이터 선택", ["샘플 데이터 사용", "파일 업로드 (CSV/Excel)"], horizontal=True)

if data_option == "샘플 데이터 사용":
    edges_df = SAMPLE_EDGES.copy()
    st.info("샘플: 10명의 스타트업 생태계 협업 네트워크")
else:
    uploaded = st.file_uploader("엣지리스트 파일 업로드", type=["csv", "xlsx"])
    if uploaded:
        edges_df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
    else:
        st.warning("Source, Target 열이 포함된 엣지리스트를 업로드해 주세요.")
        st.stop()

st.dataframe(edges_df, use_container_width=True)

# --- 네트워크 설정 ---
st.markdown("### 2️⃣ 네트워크 설정")
col1, col2 = st.columns(2)
with col1:
    source_col = st.selectbox("Source 열", edges_df.columns, index=0)
    target_col = st.selectbox("Target 열", edges_df.columns, index=min(1, len(edges_df.columns)-1))
with col2:
    weight_cols = ["없음"] + list(edges_df.columns)
    weight_col = st.selectbox("Weight 열 (선택)", weight_cols,
                              index=weight_cols.index("Weight") if "Weight" in weight_cols else 0)
    graph_type = st.selectbox("네트워크 유형", ["무방향 (Undirected)", "방향 (Directed)"])

is_directed = "방향" in graph_type

# --- 그래프 생성 ---
if is_directed:
    G = nx.DiGraph()
else:
    G = nx.Graph()

for _, row in edges_df.iterrows():
    s, t = str(row[source_col]), str(row[target_col])
    w = row[weight_col] if weight_col != "없음" else 1
    G.add_edge(s, t, weight=w)

# --- 분석 실행 ---
if st.button("🚀 SNA 분석 실행", type="primary", use_container_width=True):
    
    # --- 기본 통계 ---
    st.markdown("### 📊 네트워크 기본 통계")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("노드 수", G.number_of_nodes())
    col2.metric("엣지 수", G.number_of_edges())
    density = nx.density(G)
    col3.metric("밀도", f"{density:.4f}")
    if not is_directed and nx.is_connected(G):
        col4.metric("평균 경로 거리", f"{nx.average_shortest_path_length(G):.3f}")
    else:
        col4.metric("연결 요소 수", nx.number_connected_components(G) if not is_directed else nx.number_weakly_connected_components(G))

    # --- 중심성 분석 ---
    st.markdown("### 🎯 중심성 분석")
    
    deg_cent = nx.degree_centrality(G)
    bet_cent = nx.betweenness_centrality(G, weight="weight" if weight_col != "없음" else None)
    clo_cent = nx.closeness_centrality(G)
    try:
        eig_cent = nx.eigenvector_centrality(G, max_iter=1000, weight="weight" if weight_col != "없음" else None)
    except:
        eig_cent = {n: 0 for n in G.nodes()}
    
    cent_df = pd.DataFrame({
        "노드": list(G.nodes()),
        "연결 중심성": [round(deg_cent[n], 4) for n in G.nodes()],
        "매개 중심성": [round(bet_cent[n], 4) for n in G.nodes()],
        "근접 중심성": [round(clo_cent[n], 4) for n in G.nodes()],
        "위세 중심성": [round(eig_cent[n], 4) for n in G.nodes()],
    })
    
    # 종합 순위
    for col_name in ["연결 중심성", "매개 중심성", "근접 중심성", "위세 중심성"]:
        cent_df[f"{col_name}_순위"] = cent_df[col_name].rank(ascending=False).astype(int)
    
    cent_df = cent_df.sort_values("연결 중심성", ascending=False)
    display_cols = ["노드", "연결 중심성", "매개 중심성", "근접 중심성", "위세 중심성"]
    st.dataframe(cent_df[display_cols], use_container_width=True)
    
    # --- 커뮤니티 탐지 ---
    st.markdown("### 🏘️ 커뮤니티 탐지")
    try:
        import community as community_louvain
        if is_directed:
            partition = community_louvain.best_partition(G.to_undirected())
        else:
            partition = community_louvain.best_partition(G)
        
        n_communities = len(set(partition.values()))
        modularity = community_louvain.modularity(partition, G.to_undirected() if is_directed else G)
        
        col1, col2 = st.columns(2)
        col1.metric("커뮤니티 수", n_communities)
        col2.metric("모듈러리티", f"{modularity:.4f}")
        
        comm_df = pd.DataFrame({"노드": list(partition.keys()), "커뮤니티": list(partition.values())})
        comm_df = comm_df.sort_values("커뮤니티")
        
        for comm_id in sorted(set(partition.values())):
            members = comm_df[comm_df["커뮤니티"] == comm_id]["노드"].tolist()
            st.markdown(f"**커뮤니티 {comm_id + 1}:** {', '.join(members)}")
        
        has_community = True
    except Exception as e:
        st.warning(f"커뮤니티 탐지를 수행할 수 없습니다: {e}")
        partition = None
        has_community = False

    # --- 시각화 ---
    st.markdown("### 🖼️ 네트워크 시각화")
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    pos = nx.spring_layout(G, k=2, seed=42)
    
    # 노드 크기 (연결 중심성 기반)
    node_sizes = [1000 + 3000 * deg_cent[n] for n in G.nodes()]
    
    # 노드 색상 (커뮤니티 기반)
    if has_community and partition:
        colors = plt.cm.Set3(np.linspace(0, 1, max(partition.values()) + 1))
        node_colors = [colors[partition[n]] for n in G.nodes()]
    else:
        node_colors = "#4ECDC4"
    
    # 엣지 두께
    if weight_col != "없음":
        edge_weights = [G[u][v]["weight"] * 0.5 for u, v in G.edges()]
    else:
        edge_weights = 1
    
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=edge_weights, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                           edgecolors="white", linewidths=2, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
    
    ax.set_title("Network Visualization", fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    
    st.pyplot(fig)
    
    # --- 핵심 노드 요약 ---
    st.markdown("### 🏆 핵심 노드 요약")
    top_degree = max(deg_cent, key=deg_cent.get)
    top_between = max(bet_cent, key=bet_cent.get)
    top_close = max(clo_cent, key=clo_cent.get)
    top_eigen = max(eig_cent, key=eig_cent.get)
    
    st.markdown(f"""
    | 중심성 유형 | 핵심 노드 | 의미 |
    |------------|----------|------|
    | 연결 중심성 | **{top_degree}** | 가장 많은 연결을 보유 |
    | 매개 중심성 | **{top_between}** | 네트워크의 중개자/브릿지 역할 |
    | 근접 중심성 | **{top_close}** | 모든 노드에 가장 빠르게 접근 |
    | 위세 중심성 | **{top_eigen}** | 영향력 있는 노드와 연결 |
    """)
    
    # --- 다운로드 ---
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        cent_df[display_cols].to_excel(writer, sheet_name="중심성", index=False)
        if has_community:
            comm_df.to_excel(writer, sheet_name="커뮤니티", index=False)
        summary = pd.DataFrame({
            "항목": ["노드 수", "엣지 수", "밀도", "커뮤니티 수", "모듈러리티"],
            "값": [G.number_of_nodes(), G.number_of_edges(), density,
                   n_communities if has_community else "-",
                   f"{modularity:.4f}" if has_community else "-"]
        })
        summary.to_excel(writer, sheet_name="기본통계", index=False)
    
    st.download_button("📥 결과 다운로드 (Excel)", buffer.getvalue(),
                       file_name="SNA_결과.xlsx", mime="application/vnd.ms-excel")

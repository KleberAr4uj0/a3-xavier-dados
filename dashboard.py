import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LinearRegression
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
 
# ─── CONFIG ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Renda & Obesidade no Brasil",
    page_icon="🇧🇷",
    layout="wide",
    initial_sidebar_state="expanded"
)
 
# ─── ESTILOS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #1a1a2e; }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    .metric-card {
        background: linear-gradient(135deg, #16213e 0%, #0f3460 100%);
        border-radius: 12px;
        padding: 16px 20px;
        border-left: 4px solid #e94560;
        margin-bottom: 8px;
    }
    .metric-card h3 { color: #a0aec0; font-size: 0.8rem; margin: 0; letter-spacing: 1px; text-transform: uppercase; }
    .metric-card p  { color: #f0f0f0; font-size: 1.6rem; font-weight: 700; margin: 4px 0 0; }
    .section-title {
        font-size: 1.3rem; font-weight: 700; color: #e2e8f0;
        border-bottom: 2px solid #e94560; padding-bottom: 6px; margin-bottom: 18px;
    }
    .insight-box {
        background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
        padding: 14px 18px; margin-top: 12px; color: #c9d1d9; font-size: 0.9rem; line-height: 1.6;
    }
    .insight-box b { color: #58a6ff; }
    body, .stApp { background-color: #0d1117; }
</style>
""", unsafe_allow_html=True)
 
# ─── DADOS ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("tabela_mestre.csv", sep=";")
    UFS = ['AC','AL','AP','AM','BA','CE','DF','ES','GO','MA','MT','MS','MG',
           'PA','PB','PR','PE','PI','RJ','RN','RS','RO','RR','SC','SP','SE','TO']
    REGIOES = {
        'AC':'Norte','AL':'Nordeste','AP':'Norte','AM':'Norte','BA':'Nordeste',
        'CE':'Nordeste','DF':'Centro-Oeste','ES':'Sudeste','GO':'Centro-Oeste',
        'MA':'Nordeste','MT':'Centro-Oeste','MS':'Centro-Oeste','MG':'Sudeste',
        'PA':'Norte','PB':'Nordeste','PR':'Sul','PE':'Nordeste','PI':'Nordeste',
        'RJ':'Sudeste','RN':'Nordeste','RS':'Sul','RO':'Norte','RR':'Norte',
        'SC':'Sul','SP':'Sudeste','SE':'Nordeste','TO':'Norte'
    }
    df['UF']     = UFS * 4
    df['Regiao'] = df['UF'].map(REGIOES)
    df.columns   = [c.strip() for c in df.columns]
    return df
 
df = load_data()
 
# ─── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🇧🇷 Painel Analítico")
    st.markdown("---")
    pagina = st.radio(
        "Navegação",
        ["🏠 Visão Geral",
         "📈 Análise 1 – Tendência Temporal",
         "🗺️ Análise 2A – Clusters de UF",
         "🔗 Análise 2B – Obesidade × Renda",
         "⏳ Análise 3 – Evolução Conjunta"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Fontes:**")
    st.markdown("- SISVAN (2020–2023)")
    st.markdown("- PNAD Contínua (2019–2023)")
    st.markdown("---")
    st.markdown("<small style='color:#666'>Projeto A3 · UNIFACS</small>", unsafe_allow_html=True)
 
# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 0 – VISÃO GERAL
# ═══════════════════════════════════════════════════════════════════════════════
if pagina == "🏠 Visão Geral":
    st.markdown("# 🇧🇷 Renda & Obesidade no Brasil")
    st.markdown("**Dashboard acadêmico** · Análise integrada dos dados SISVAN + PNAD Contínua (2020–2023)")
    st.markdown("---")
 
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    df20 = df[df['Ano'] == 2020]
    df23 = df[df['Ano'] == 2023]
    obesos_20 = df20['% Obesos'].mean()
    obesos_23 = df23['% Obesos'].mean()
    renda_20  = df20['Renda Mediana (R$)'].mean()
    renda_23  = df23['Renda Mediana (R$)'].mean()
 
    with col1:
        st.markdown(f"""<div class='metric-card'>
            <h3>Obesidade 2020</h3><p>{obesos_20:.1f}%</p></div>""", unsafe_allow_html=True)
    with col2:
        delta_ob = obesos_23 - obesos_20
        arrow = "▲" if delta_ob > 0 else "▼"
        st.markdown(f"""<div class='metric-card'>
            <h3>Obesidade 2023</h3><p>{obesos_23:.1f}% <small style='font-size:0.9rem;color:#f6ad55'>{arrow}{abs(delta_ob):.1f}pp</small></p></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card'>
            <h3>Renda Mediana 2020*</h3><p>R$ {renda_20:,.0f}</p></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class='metric-card'>
            <h3>Renda Mediana 2023</h3><p>R$ {renda_23:,.0f}</p></div>""", unsafe_allow_html=True)
 
    st.caption("* Renda PNAD 2020 usa referência 2019 (PNAD não realizada em 2020 por COVID)")
    st.markdown("---")
 
    # Mapa de calor por região
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<div class='section-title'>Obesidade Média por Região e Ano</div>", unsafe_allow_html=True)
        pivot_ob = df.groupby(['Regiao','Ano'])['% Obesos'].mean().reset_index()
        pivot_ob = pivot_ob.pivot(index='Regiao', columns='Ano', values='% Obesos')
        fig = px.imshow(pivot_ob, text_auto='.1f', color_continuous_scale='Reds',
                        labels=dict(color="% Obesos"), aspect='auto')
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=280, margin=dict(t=10,b=10,l=10,r=10)
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with col_b:
        st.markdown("<div class='section-title'>Renda Mediana por Região e Ano</div>", unsafe_allow_html=True)
        pivot_rn = df.groupby(['Regiao','Ano'])['Renda Mediana (R$)'].mean().reset_index()
        pivot_rn = pivot_rn.pivot(index='Regiao', columns='Ano', values='Renda Mediana (R$)')
        fig2 = px.imshow(pivot_rn, text_auto='.0f', color_continuous_scale='Blues',
                         labels=dict(color="Renda Mediana"), aspect='auto')
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=280, margin=dict(t=10,b=10,l=10,r=10)
        )
        st.plotly_chart(fig2, use_container_width=True)
 
    st.markdown("<div class='insight-box'>📌 Use o menu lateral para navegar pelas análises detalhadas.</div>",
                unsafe_allow_html=True)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 1 – TENDÊNCIA TEMPORAL DA RENDA
# ═══════════════════════════════════════════════════════════════════════════════
elif pagina == "📈 Análise 1 – Tendência Temporal":
    st.markdown("# 📈 Análise 1 – Tendência Temporal da Renda")
    st.markdown("**Pergunta:** O poder aquisitivo do brasileiro cresceu entre 2020–2023?")
    st.markdown("---")
 
    # Atenção: renda 2020/2021 usa PNAD 2019; 2022/2023 usa PNAD 2022/2023
    # Normalizar para comparação real — usar apenas 2022 e 2023
    anos_renda = df.groupby('Ano').agg(
        renda_mediana=('Renda Mediana (R$)', 'mean'),
        renda_media=('Renda Média (R$)', 'mean'),
        renda_q25=('Renda Q25 (R$)', 'mean'),
        renda_q75=('Renda Q75 (R$)', 'mean'),
        obesos=('% Obesos', 'mean')
    ).reset_index()
 
    col1, col2 = st.columns([3, 2])
 
    with col1:
        st.markdown("<div class='section-title'>Renda Mediana e Média por Ano (média das UFs)</div>",
                    unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=anos_renda['Ano'], y=anos_renda['renda_mediana'],
            mode='lines+markers', name='Renda Mediana',
            line=dict(color='#58a6ff', width=3),
            marker=dict(size=9)
        ))
        fig.add_trace(go.Scatter(
            x=anos_renda['Ano'], y=anos_renda['renda_media'],
            mode='lines+markers', name='Renda Média',
            line=dict(color='#f97316', width=3, dash='dash'),
            marker=dict(size=9)
        ))
        fig.add_trace(go.Scatter(
            x=list(anos_renda['Ano']) + list(anos_renda['Ano'])[::-1],
            y=list(anos_renda['renda_q75']) + list(anos_renda['renda_q25'])[::-1],
            fill='toself', fillcolor='rgba(88,166,255,0.1)',
            line=dict(color='rgba(0,0,0,0)'), name='IQR (Q25–Q75)',
            hoverinfo='skip'
        ))
        fig.add_vrect(x0=2021.5, x1=2022.5, fillcolor='rgba(255,193,7,0.08)',
                      annotation_text="Mudança<br>PNAD ref.", annotation_position="top left",
                      line_width=0)
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=360,
            xaxis=dict(tickmode='linear', dtick=1, gridcolor='#21262d'),
            yaxis=dict(gridcolor='#21262d', title='R$'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            hovermode='x unified', margin=dict(t=10)
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with col2:
        st.markdown("<div class='section-title'>Tabela Resumo</div>", unsafe_allow_html=True)
        tabela = anos_renda[['Ano','renda_mediana','renda_media','renda_q25','renda_q75']].copy()
        tabela.columns = ['Ano','Mediana','Média','Q25','Q75']
        tabela = tabela.set_index('Ano')
        st.dataframe(tabela.style.format("R$ {:,.0f}").background_gradient(cmap='Blues', axis=0),
                     use_container_width=True)
        st.markdown("""<div class='insight-box'>
⚠️ <b>Atenção metodológica:</b> Os dados de renda 2020 e 2021
usam a PNAD de 2019 (levantamento suspenso em 2020 por COVID-19).
A queda aparente em 2022 reflete a atualização para a PNAD 2022,
não necessariamente redução real de renda.
</div>""", unsafe_allow_html=True)
 
    # Evolução por Região
    st.markdown("---")
    st.markdown("<div class='section-title'>Renda Mediana por Região ao Longo do Tempo</div>",
                unsafe_allow_html=True)
    reg_ano = df.groupby(['Regiao','Ano'])['Renda Mediana (R$)'].mean().reset_index()
    fig3 = px.line(reg_ano, x='Ano', y='Renda Mediana (R$)', color='Regiao',
                   markers=True, color_discrete_sequence=px.colors.qualitative.Set2)
    fig3.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0', height=350,
        xaxis=dict(tickmode='linear', dtick=1, gridcolor='#21262d'),
        yaxis=dict(gridcolor='#21262d'),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
        hovermode='x unified', margin=dict(t=10)
    )
    st.plotly_chart(fig3, use_container_width=True)
 
    # Evolução da obesidade
    st.markdown("<div class='section-title'>Evolução da Obesidade (%) por Ano</div>",
                unsafe_allow_html=True)
    ob_reg = df.groupby(['Regiao','Ano'])['% Obesos'].mean().reset_index()
    fig4 = px.bar(ob_reg, x='Ano', y='% Obesos', color='Regiao', barmode='group',
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig4.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0', height=320,
        xaxis=dict(gridcolor='#21262d'), yaxis=dict(gridcolor='#21262d'),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
        margin=dict(t=10)
    )
    st.plotly_chart(fig4, use_container_width=True)
 
    st.markdown("""<div class='insight-box'>
📊 <b>Resposta:</b> Com as ressalvas metodológicas sobre a base de renda,
os dados PNAD 2022–2023 mostram leve crescimento da renda mediana nas regiões Sul,
Sudeste e Centro-Oeste. A obesidade, por sua vez, cresceu consistentemente em
<b>todas as regiões</b> entre 2020 e 2021, com leve estabilização em 2022–2023.
</div>""", unsafe_allow_html=True)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2A – CLUSTERS K-MEANS
# ═══════════════════════════════════════════════════════════════════════════════
elif pagina == "🗺️ Análise 2A – Clusters de UF":
    st.markdown("# 🗺️ Análise 2A – Agrupamento de UFs por Perfil (K-Means)")
    st.markdown("**Pergunta:** Existem grupos de estados com perfis semelhantes de renda e obesidade?")
    st.markdown("---")
 
    # Usar médias das UFs (todos os anos)
    uf_mean = df.groupby('UF').agg(
        obesidade=('% Obesos', 'mean'),
        renda_mediana=('Renda Mediana (R$)', 'mean'),
        renda_media=('Renda Média (R$)', 'mean'),
        imc_medio=('IMC Médio', 'mean'),
        regiao=('Regiao', 'first')
    ).reset_index()
 
    features = ['obesidade', 'renda_mediana', 'renda_media', 'imc_medio']
    X = uf_mean[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
 
    col_ctrl, _ = st.columns([1, 3])
    with col_ctrl:
        n_clusters = st.slider("Número de clusters (K)", 2, 6, 3)
 
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    uf_mean['Cluster'] = kmeans.fit_predict(X_scaled).astype(str)
    sil = silhouette_score(X_scaled, kmeans.labels_) if n_clusters > 1 else 0
 
    col1, col2 = st.columns([3, 2])
 
    with col1:
        st.markdown("<div class='section-title'>Dispersão: Obesidade × Renda Mediana</div>",
                    unsafe_allow_html=True)
        fig = px.scatter(
            uf_mean, x='renda_mediana', y='obesidade',
            color='Cluster', text='UF', size=[12]*len(uf_mean),
            color_discrete_sequence=px.colors.qualitative.Set1,
            hover_data={'regiao': True, 'renda_media': ':.0f', 'imc_medio': ':.2f'}
        )
        fig.update_traces(textposition='top center', textfont_size=10)
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=420,
            xaxis=dict(gridcolor='#21262d', title='Renda Mediana (R$)'),
            yaxis=dict(gridcolor='#21262d', title='% Obesos (média 2020–2023)'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            margin=dict(t=10)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.metric("Silhouette Score", f"{sil:.3f}",
                  help="Quanto mais próximo de 1, melhor a separação entre clusters")
 
    with col2:
        st.markdown("<div class='section-title'>Composição dos Clusters</div>",
                    unsafe_allow_html=True)
        for c in sorted(uf_mean['Cluster'].unique()):
            ufs_c = uf_mean[uf_mean['Cluster'] == c]['UF'].tolist()
            st.markdown(f"**Cluster {c}:** {', '.join(ufs_c)}")
        st.markdown("---")
        st.markdown("<div class='section-title'>Perfil Médio por Cluster</div>",
                    unsafe_allow_html=True)
        perfil = uf_mean.groupby('Cluster')[['obesidade','renda_mediana']].mean().round(2)
        perfil.columns = ['Obesidade (%)','Renda Mediana']
        st.dataframe(perfil.style.format({'Obesidade (%)': '{:.1f}%', 'Renda Mediana': 'R$ {:,.0f}'}),
                     use_container_width=True)
 
    # Elbow + Silhouette
    st.markdown("---")
    st.markdown("<div class='section-title'>Método do Cotovelo e Silhouette Score</div>",
                unsafe_allow_html=True)
    ks = range(2, 8)
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, km.labels_))
 
    fig_ev = make_subplots(specs=[[{"secondary_y": True}]])
    fig_ev.add_trace(go.Scatter(x=list(ks), y=inertias, mode='lines+markers',
                                name='Inércia (Cotovelo)',
                                line=dict(color='#f97316', width=2), marker=dict(size=8)),
                     secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=list(ks), y=sils, mode='lines+markers',
                                name='Silhouette Score',
                                line=dict(color='#34d399', width=2), marker=dict(size=8)),
                     secondary_y=True)
    fig_ev.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0', height=300,
        xaxis=dict(gridcolor='#21262d', title='K (nº de clusters)', tickmode='linear', dtick=1),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
        margin=dict(t=10)
    )
    fig_ev.update_yaxes(title_text="Inércia", gridcolor='#21262d', secondary_y=False)
    fig_ev.update_yaxes(title_text="Silhouette", secondary_y=True)
    st.plotly_chart(fig_ev, use_container_width=True)
 
    st.markdown("""<div class='insight-box'>
📊 <b>Resposta:</b> Sim — os estados se agrupam em perfis distintos.
Com K=3, geralmente emerge um grupo de <b>alta renda + obesidade moderada</b> (Sul/Sudeste),
um grupo de <b>baixa renda + obesidade variável</b> (Norte/Nordeste) e um grupo intermediário.
O Silhouette Score indica a qualidade da separação; K=3 costuma ser o ponto ótimo pelo cotovelo.
</div>""", unsafe_allow_html=True)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2B – CORRELAÇÃO OBESIDADE × RENDA
# ═══════════════════════════════════════════════════════════════════════════════
elif pagina == "🔗 Análise 2B – Obesidade × Renda":
    st.markdown("# 🔗 Análise 2B – Correlação Obesidade × Renda (Regressão Múltipla)")
    st.markdown("**Pergunta:** Regiões com maior renda têm maior ou menor prevalência de obesidade?")
    st.markdown("---")
 
    # Regressão múltipla
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    import statsmodels.api as sm
 
    df_reg = df[['% Obesos','Renda Mediana (R$)','Renda Média (R$)','IMC Médio','Regiao']].dropna()
    X_r = df_reg[['Renda Mediana (R$)','Renda Média (R$)']].values
    y_r = df_reg['% Obesos'].values
 
    X_sm = sm.add_constant(df_reg[['Renda Mediana (R$)','Renda Média (R$)']])
    model = sm.OLS(y_r, X_sm).fit()
 
    col1, col2 = st.columns([3, 2])
 
    with col1:
        st.markdown("<div class='section-title'>Dispersão: % Obesos × Renda Mediana</div>",
                    unsafe_allow_html=True)
        fig = px.scatter(
            df, x='Renda Mediana (R$)', y='% Obesos',
            color='Regiao', trendline='ols',
            color_discrete_sequence=px.colors.qualitative.Set2,
            hover_data=['UF', 'Ano']
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=420,
            xaxis=dict(gridcolor='#21262d'),
            yaxis=dict(gridcolor='#21262d'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            margin=dict(t=10)
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with col2:
        st.markdown("<div class='section-title'>Sumário da Regressão</div>",
                    unsafe_allow_html=True)
        r2 = model.rsquared
        coef_mediana = model.params['Renda Mediana (R$)']
        coef_media   = model.params['Renda Média (R$)']
        p_mediana    = model.pvalues['Renda Mediana (R$)']
        p_media      = model.pvalues['Renda Média (R$)']
 
        st.markdown(f"""<div class='metric-card'>
            <h3>R² do Modelo</h3><p>{r2:.3f}</p></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class='metric-card'>
            <h3>Coef. Renda Mediana</h3>
            <p>{coef_mediana:+.4f} <small style='font-size:0.8rem;color:#a0aec0'>(p={p_mediana:.3f})</small></p>
            </div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class='metric-card'>
            <h3>Coef. Renda Média</h3>
            <p>{coef_media:+.4f} <small style='font-size:0.8rem;color:#a0aec0'>(p={p_media:.3f})</small></p>
            </div>""", unsafe_allow_html=True)
 
        corr_val = df['% Obesos'].corr(df['Renda Mediana (R$)'])
        st.markdown(f"""<div class='metric-card'>
            <h3>Correlação de Pearson</h3><p>{corr_val:+.3f}</p></div>""", unsafe_allow_html=True)
 
    # Heatmap de correlação
    st.markdown("---")
    st.markdown("<div class='section-title'>Matriz de Correlação — Variáveis Numéricas</div>",
                unsafe_allow_html=True)
    num_cols = ['% Obesos','Renda Mediana (R$)','Renda Média (R$)','IMC Médio','IMC Mediano']
    corr_matrix = df[num_cols].corr()
    fig_corr = px.imshow(corr_matrix, text_auto='.2f', color_continuous_scale='RdBu_r',
                         zmin=-1, zmax=1, aspect='auto')
    fig_corr.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0', height=380, margin=dict(t=10)
    )
    st.plotly_chart(fig_corr, use_container_width=True)
 
    # Boxplot obesidade por região
    st.markdown("<div class='section-title'>Distribuição da Obesidade por Região</div>",
                unsafe_allow_html=True)
    fig_box = px.box(df, x='Regiao', y='% Obesos', color='Regiao',
                     color_discrete_sequence=px.colors.qualitative.Set2,
                     points='all', hover_data=['UF','Ano'])
    fig_box.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0', height=360,
        xaxis=dict(gridcolor='#21262d'),
        yaxis=dict(gridcolor='#21262d'),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
        showlegend=False, margin=dict(t=10)
    )
    st.plotly_chart(fig_box, use_container_width=True)
 
    st.markdown(f"""<div class='insight-box'>
📊 <b>Resposta:</b> A correlação de Pearson é <b>{corr_val:+.3f}</b> — {'positiva fraca, indicando que estados com maior renda tendem a ter <b>ligeiramente mais obesidade</b>' if corr_val > 0 else 'negativa, indicando que estados com maior renda tendem a ter <b>menos obesidade</b>'}.
O R² do modelo múltiplo é <b>{r2:.3f}</b>, indicando que renda explica {r2*100:.1f}% da variância na obesidade.
Isso sugere que <b>outros fatores</b> (acesso à saúde, sedentarismo, alimentação) têm peso relevante.
</div>""", unsafe_allow_html=True)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 3 – EVOLUÇÃO CONJUNTA
# ═══════════════════════════════════════════════════════════════════════════════
elif pagina == "⏳ Análise 3 – Evolução Conjunta":
    st.markdown("# ⏳ Análise 3 – Evolução Conjunta no Tempo (Regressão)")
    st.markdown("**Pergunta:** Enquanto a renda variou, o que aconteceu com a obesidade no mesmo período?")
    st.markdown("---")
 
    import statsmodels.api as sm
 
    # Índice de ano codificado (0=2020, 1=2021, 2=2022, 3=2023)
    df_t = df.copy()
    df_t['Ano_idx'] = df_t['Ano'] - 2020
 
    # Regressão: obesidade ~ ano
    X_ob = sm.add_constant(df_t['Ano_idx'])
    model_ob = sm.OLS(df_t['% Obesos'], X_ob).fit()
 
    # Regressão: renda ~ ano (2022–2023 apenas para evitar quebra metodológica)
    df_r22 = df_t[df_t['Ano'] >= 2022].copy()
    df_r22['Ano_idx2'] = df_r22['Ano'] - 2022
    X_rn = sm.add_constant(df_r22['Ano_idx2'])
    model_rn = sm.OLS(df_r22['Renda Mediana (R$)'], X_rn).fit()
 
    col1, col2 = st.columns(2)
 
    with col1:
        st.markdown("<div class='section-title'>Tendência da Obesidade (2020–2023)</div>",
                    unsafe_allow_html=True)
        ano_ob = df_t.groupby('Ano')['% Obesos'].agg(['mean','std']).reset_index()
        ano_ob.columns = ['Ano','media','std']
        pred_anos = np.array([0,1,2,3])
        pred_y = model_ob.params['const'] + model_ob.params['Ano_idx'] * pred_anos
 
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(ano_ob['Ano']) + list(ano_ob['Ano'])[::-1],
            y=list(ano_ob['media'] + ano_ob['std']) + list(ano_ob['media'] - ano_ob['std'])[::-1],
            fill='toself', fillcolor='rgba(249,115,22,0.15)',
            line=dict(color='rgba(0,0,0,0)'), name='±1 Desvio Padrão', hoverinfo='skip'
        ))
        fig.add_trace(go.Scatter(
            x=ano_ob['Ano'], y=ano_ob['media'],
            mode='lines+markers', name='Média Nacional',
            line=dict(color='#f97316', width=3), marker=dict(size=9)
        ))
        fig.add_trace(go.Scatter(
            x=[2020,2021,2022,2023], y=pred_y,
            mode='lines', name=f'Tendência (β={model_ob.params["Ano_idx"]:+.2f} pp/ano)',
            line=dict(color='#fbbf24', width=2, dash='dot')
        ))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=350,
            xaxis=dict(gridcolor='#21262d', tickmode='linear', dtick=1),
            yaxis=dict(gridcolor='#21262d', title='% Obesos'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            hovermode='x unified', margin=dict(t=10)
        )
        st.plotly_chart(fig, use_container_width=True)
 
        coef_ob = model_ob.params['Ano_idx']
        p_ob = model_ob.pvalues['Ano_idx']
        r2_ob = model_ob.rsquared
        sig = "✅ significativa" if p_ob < 0.05 else "❌ não significativa"
        st.markdown(f"""<div class='insight-box'>
β = <b>{coef_ob:+.2f} pp/ano</b> &nbsp;|&nbsp; p-valor = {p_ob:.3f} ({sig}) &nbsp;|&nbsp; R² = {r2_ob:.3f}
</div>""", unsafe_allow_html=True)
 
    with col2:
        st.markdown("<div class='section-title'>Tendência da Renda Mediana (2022–2023)*</div>",
                    unsafe_allow_html=True)
        ano_rn = df_r22.groupby('Ano')['Renda Mediana (R$)'].agg(['mean','std']).reset_index()
        ano_rn.columns = ['Ano','media','std']
        pred_anos_r = np.array([0, 1])
        pred_yr = model_rn.params['const'] + model_rn.params['Ano_idx2'] * pred_anos_r
 
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=list(ano_rn['Ano']) + list(ano_rn['Ano'])[::-1],
            y=list(ano_rn['media'] + ano_rn['std']) + list(ano_rn['media'] - ano_rn['std'])[::-1],
            fill='toself', fillcolor='rgba(88,166,255,0.15)',
            line=dict(color='rgba(0,0,0,0)'), name='±1 Desvio Padrão', hoverinfo='skip'
        ))
        fig2.add_trace(go.Scatter(
            x=ano_rn['Ano'], y=ano_rn['media'],
            mode='lines+markers', name='Média Nacional',
            line=dict(color='#58a6ff', width=3), marker=dict(size=9)
        ))
        fig2.add_trace(go.Scatter(
            x=[2022, 2023], y=pred_yr,
            mode='lines', name=f'Tendência (β={model_rn.params["Ano_idx2"]:+.0f} R$/ano)',
            line=dict(color='#34d399', width=2, dash='dot')
        ))
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=350,
            xaxis=dict(gridcolor='#21262d', tickmode='linear', dtick=1),
            yaxis=dict(gridcolor='#21262d', title='Renda Mediana (R$)'),
            legend=dict(bgcolor='rgba(0,0,0,0)'),
            hovermode='x unified', margin=dict(t=10)
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("* Apenas 2022–2023 para mesma base PNAD")
 
        coef_rn = model_rn.params['Ano_idx2']
        p_rn = model_rn.pvalues['Ano_idx2']
        r2_rn = model_rn.rsquared
        sig_r = "✅ significativa" if p_rn < 0.05 else "❌ não conclusiva (n pequeno)"
        st.markdown(f"""<div class='insight-box'>
β = <b>{coef_rn:+.0f} R$/ano</b> &nbsp;|&nbsp; p-valor = {p_rn:.3f} ({sig_r}) &nbsp;|&nbsp; R² = {r2_rn:.3f}
</div>""", unsafe_allow_html=True)
 
    # Evolução paralela por UF (linha dual axis)
    st.markdown("---")
    st.markdown("<div class='section-title'>Evolução Paralela por UF — Selecione os Estados</div>",
                unsafe_allow_html=True)
    all_ufs = sorted(df['UF'].unique())
    sel_ufs = st.multiselect("Estados para comparar:", all_ufs, default=['SP','RJ','BA','AM','SC'])
 
    if sel_ufs:
        df_sel = df[df['UF'].isin(sel_ufs)]
        fig3 = make_subplots(specs=[[{"secondary_y": True}]])
        colors = px.colors.qualitative.Plotly
        for i, uf in enumerate(sel_ufs):
            df_uf = df_sel[df_sel['UF'] == uf].sort_values('Ano')
            c = colors[i % len(colors)]
            fig3.add_trace(go.Scatter(
                x=df_uf['Ano'], y=df_uf['% Obesos'], mode='lines+markers',
                name=f'{uf} – Obesidade', line=dict(color=c, width=2),
                marker=dict(size=7)
            ), secondary_y=False)
            fig3.add_trace(go.Scatter(
                x=df_uf['Ano'], y=df_uf['Renda Mediana (R$)'], mode='lines+markers',
                name=f'{uf} – Renda', line=dict(color=c, width=2, dash='dash'),
                marker=dict(size=7, symbol='diamond')
            ), secondary_y=True)
 
        fig3.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0', height=420,
            xaxis=dict(gridcolor='#21262d', tickmode='linear', dtick=1),
            legend=dict(bgcolor='rgba(0,0,0,0)', font_size=11),
            hovermode='x unified', margin=dict(t=10)
        )
        fig3.update_yaxes(title_text="% Obesos", gridcolor='#21262d', secondary_y=False)
        fig3.update_yaxes(title_text="Renda Mediana (R$)", secondary_y=True)
        st.plotly_chart(fig3, use_container_width=True)
 
    st.markdown(f"""<div class='insight-box'>
📊 <b>Resposta:</b> A obesidade cresceu <b>{coef_ob:+.2f} pontos percentuais/ano</b> em média no período.
Ao mesmo tempo, a renda mediana (base comparável 2022–2023) variou <b>{coef_rn:+.0f} R$/ano</b>.
As trajetórias <b>não seguem padrão inverso direto</b>: mesmo estados com renda crescente viram
obesidade aumentar, reforçando que a relação é mediada por hábitos alimentares, sedentarismo e
acesso a alimentos ultraprocessados.
</div>""", unsafe_allow_html=True)

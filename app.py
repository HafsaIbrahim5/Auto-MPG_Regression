import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Auto-MPG Predictor | ANN",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:wght@300;400;600;700&family=Share+Tech+Mono&display=swap');

:root {
    --bg-primary:#050d1a; --bg-secondary:#0a1628; --bg-card:#0d1f3c;
    --accent-cyan:#00d4ff; --accent-blue:#0066ff; --accent-purple:#7b2fff;
    --accent-orange:#ff6b35; --text-primary:#e8f4fd; --text-muted:#7a9db5;
    --border:#1a3a5c;
    --gradient-main:linear-gradient(135deg,#00d4ff 0%,#0066ff 50%,#7b2fff 100%);
    --gradient-card:linear-gradient(145deg,#0d1f3c 0%,#0a1628 100%);
}
.stApp { background:var(--bg-primary)!important; color:var(--text-primary)!important; font-family:'Exo 2',sans-serif!important; }
#MainMenu,footer,header{visibility:hidden}
.stDeployButton{display:none}
::-webkit-scrollbar{width:6px}
::-webkit-scrollbar-track{background:var(--bg-primary)}
::-webkit-scrollbar-thumb{background:var(--accent-blue);border-radius:3px}

section[data-testid="stSidebar"]{background:linear-gradient(180deg,#060e1e 0%,#0a1628 100%)!important;border-right:1px solid var(--border)}
section[data-testid="stSidebar"] *{color:var(--text-primary)!important}

.hero-banner{background:linear-gradient(135deg,#060e1e 0%,#0d1f3c 40%,#0a1628 100%);border:1px solid rgba(0,212,255,0.3);border-radius:20px;padding:50px 40px;margin-bottom:30px;text-align:center;position:relative;overflow:hidden}
.hero-banner::before{content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;background:radial-gradient(circle at 30% 50%,rgba(0,102,255,0.08) 0%,transparent 50%),radial-gradient(circle at 70% 50%,rgba(0,212,255,0.06) 0%,transparent 50%);pointer-events:none}
.hero-title{font-family:'Orbitron',monospace;font-size:2.8em;font-weight:900;background:linear-gradient(135deg,#00d4ff,#0066ff,#7b2fff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:10px;letter-spacing:2px}
.hero-subtitle{font-family:'Exo 2',sans-serif;font-size:1.15em;color:#7a9db5;margin-bottom:25px;letter-spacing:1px}
.hero-badges{display:flex;justify-content:center;gap:12px;flex-wrap:wrap;margin-top:20px}
.badge{background:rgba(0,102,255,0.12);border:1px solid rgba(0,212,255,0.4);color:var(--accent-cyan);padding:6px 18px;border-radius:20px;font-size:0.82em;font-family:'Share Tech Mono',monospace;letter-spacing:1px}

.metric-card{background:var(--gradient-card);border:1px solid rgba(0,212,255,0.2);border-radius:14px;padding:22px 18px;text-align:center;position:relative;overflow:hidden;transition:transform 0.2s,border-color 0.2s;margin-bottom:8px}
.metric-card:hover{transform:translateY(-3px);border-color:rgba(0,212,255,0.5)}
.metric-card::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:var(--gradient-main)}
.metric-value{font-family:'Orbitron',monospace;font-size:1.9em;font-weight:700;color:var(--accent-cyan);display:block}
.metric-label{font-size:0.8em;color:var(--text-muted);text-transform:uppercase;letter-spacing:1.5px;margin-top:6px;font-family:'Exo 2',sans-serif}
.metric-icon{font-size:1.6em;margin-bottom:8px}

.section-header{font-family:'Orbitron',monospace;font-size:1.1em;font-weight:700;color:var(--accent-cyan);letter-spacing:2px;text-transform:uppercase;border-left:4px solid var(--accent-blue);padding-left:16px;margin:30px 0 20px 0}
.info-card{background:var(--gradient-card);border:1px solid var(--border);border-radius:14px;padding:24px;margin:12px 0}
.info-card h4{color:var(--accent-cyan);font-family:'Orbitron',monospace;font-size:0.95em;letter-spacing:1px;margin-bottom:10px}

.pipeline-container{display:flex;align-items:center;justify-content:center;gap:0;flex-wrap:wrap;margin:20px 0}
.pipeline-step{background:var(--gradient-card);border:1px solid rgba(0,212,255,0.25);border-radius:12px;padding:18px 16px;text-align:center;min-width:110px;flex:1;max-width:140px}
.pipeline-step .step-num{font-family:'Orbitron',monospace;font-size:1.4em;font-weight:900;background:var(--gradient-main);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.pipeline-step .step-title{font-size:0.75em;color:var(--text-primary);font-weight:600;text-transform:uppercase;letter-spacing:0.5px;margin-top:6px}
.pipeline-arrow{color:var(--accent-cyan);font-size:1.5em;padding:0 4px;opacity:0.5}

.nn-container{background:var(--gradient-card);border:1px solid rgba(0,212,255,0.2);border-radius:16px;padding:30px;margin:16px 0}

.prediction-result{background:linear-gradient(135deg,rgba(0,212,255,0.08),rgba(0,102,255,0.08));border:2px solid rgba(0,212,255,0.5);border-radius:18px;padding:35px;text-align:center;margin:20px 0}
.prediction-value{font-family:'Orbitron',monospace;font-size:3.5em;font-weight:900;background:linear-gradient(135deg,#00d4ff,#0066ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}

.profile-card{background:linear-gradient(145deg,#0d1f3c,#0a1628);border:1px solid rgba(0,212,255,0.3);border-radius:20px;padding:35px;text-align:center;position:relative;overflow:hidden}
.profile-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:var(--gradient-main)}
.social-btn{background:rgba(0,102,255,0.15);border:1px solid rgba(0,212,255,0.4);color:var(--accent-cyan)!important;padding:9px 20px;border-radius:25px;text-decoration:none!important;font-size:0.85em;font-family:'Exo 2',sans-serif;font-weight:600;display:inline-block;margin:4px}
.tech-tag{background:rgba(123,47,255,0.18);border:1px solid rgba(123,47,255,0.4);color:#b57fff;padding:3px 12px;border-radius:12px;font-size:0.75em;font-family:'Share Tech Mono',monospace;display:inline-block;margin:3px}

.stTabs [data-baseweb="tab-list"]{background:var(--bg-secondary)!important;border-radius:12px;padding:5px;border:1px solid var(--border);gap:4px}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:var(--text-muted)!important;border-radius:8px!important;font-family:'Exo 2',sans-serif!important;font-weight:600!important;padding:10px 18px!important;border:none!important}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,rgba(0,102,255,0.3),rgba(0,212,255,0.2))!important;color:var(--accent-cyan)!important;border:1px solid rgba(0,212,255,0.4)!important}
.stTabs [data-baseweb="tab-panel"]{background:transparent!important;padding-top:20px!important}

.stButton > button{background:linear-gradient(135deg,#0066ff,#00d4ff)!important;color:#000!important;border:none!important;border-radius:10px!important;font-family:'Orbitron',monospace!important;font-weight:700!important;font-size:0.85em!important;letter-spacing:1px!important;padding:12px 28px!important;transition:all 0.2s!important}
.stButton > button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 24px rgba(0,212,255,0.35)!important}

.streamlit-expanderHeader{background:var(--bg-card)!important;border:1px solid var(--border)!important;border-radius:10px!important;color:var(--text-primary)!important;font-family:'Exo 2',sans-serif!important;font-weight:600!important}
.streamlit-expanderContent{background:var(--bg-secondary)!important;border:1px solid var(--border)!important;border-top:none!important}

div[data-testid="stNumberInput"] input,div[data-testid="stTextInput"] input{background:var(--bg-card)!important;border:1px solid var(--border)!important;color:var(--text-primary)!important;border-radius:8px!important}
</style>
""", unsafe_allow_html=True)


# ─── DATA LOADING ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_and_preprocess():
    try:
        url = "http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
        col_names = ['mpg','cylinders','displacement','horsepower','weight',
                     'acceleration','model_year','origin']
        raw = pd.read_csv(url, names=col_names, na_values='?',
                          comment='\t', sep=' ', skipinitialspace=True)
    except Exception:
        dataset_path = keras.utils.get_file(
            "auto-mpg.data",
            "http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
        )
        col_names = ['mpg','cylinders','displacement','horsepower','weight',
                     'acceleration','model_year','origin']
        raw = pd.read_csv(dataset_path, names=col_names, na_values='?',
                          comment='\t', sep=' ', skipinitialspace=True)
    raw = raw.dropna()
    raw['horsepower'] = raw['horsepower'].astype(float)
    origin = raw.pop('origin')
    raw['UK']     = (origin == 1).astype(int)
    raw['Europe'] = (origin == 2).astype(int)
    raw['USA']    = (origin == 3).astype(int)
    return raw


@st.cache_data(show_spinner=False)
def get_processed_data():
    raw = load_and_preprocess()
    y = raw['mpg'].values
    X = raw.drop(columns=['mpg']).values
    feature_names = list(raw.drop(columns=['mpg']).columns)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1,1)).flatten()
    X_train,X_test,y_train,y_test = train_test_split(X_scaled,y_scaled,test_size=0.2,random_state=42)
    return X_train,X_test,y_train,y_test,scaler_X,scaler_y,feature_names,raw


def build_model(input_dim,hidden_units=16,n_layers=3,activation='relu',optimizer='adam',dropout=0.0):
    model = keras.Sequential()
    model.add(keras.Input(shape=(input_dim,)))
    for _ in range(n_layers):
        model.add(layers.Dense(hidden_units,activation=activation))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1))
    model.compile(loss='mse',optimizer=optimizer,metrics=['mae','mse'])
    return model


@st.cache_resource(show_spinner=False)
def get_trained_model():
    X_train,X_test,y_train,y_test,scaler_X,scaler_y,feature_names,raw = get_processed_data()
    model = build_model(X_train.shape[1])
    cb = [
        callbacks.EarlyStopping(monitor='val_loss',patience=25,restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.2,patience=10,min_lr=1e-5),
    ]
    history = model.fit(X_train,y_train,epochs=500,validation_split=0.1,
                        callbacks=cb,verbose=0,batch_size=32)
    return model,history


# ─── PLOTLY THEME ────────────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(13,31,60,0.6)',
    font=dict(family='Exo 2,sans-serif',color='#e8f4fd',size=12),
    xaxis=dict(gridcolor='rgba(26,58,92,0.8)',linecolor='#1a3a5c',tickfont=dict(color='#7a9db5')),
    yaxis=dict(gridcolor='rgba(26,58,92,0.8)',linecolor='#1a3a5c',tickfont=dict(color='#7a9db5')),
    margin=dict(l=50,r=30,t=50,b=50),
)
C = ['#00d4ff','#0066ff','#7b2fff','#ff6b35','#00ff99','#ffcc00']


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:20px 0 10px'>
      <div style='font-family:Orbitron,monospace;font-size:1.1em;font-weight:900;
                  background:linear-gradient(135deg,#00d4ff,#0066ff,#7b2fff);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  background-clip:text;letter-spacing:2px'>AUTO-MPG</div>
      <div style='font-family:"Exo 2",sans-serif;font-size:0.72em;color:#7a9db5;
                  letter-spacing:3px;text-transform:uppercase;margin-top:4px'>ANN Regression</div>
    </div>
    <hr style='border-color:#1a3a5c;margin:8px 0 14px'>
    """, unsafe_allow_html=True)

    PAGES = {
        "🏠  Home":                "home",
        "📊  Dataset Explorer":    "dataset",
        "🔬  EDA & Visualizations":"eda",
        "🧠  Model Architecture":  "architecture",
        "⚙️  Hyperparameter Tuning":"training",
        "📈  Model Evaluation":    "evaluation",
        "🔮  Live Prediction":     "prediction",
        "👤  About":               "about",
    }
    if "page" not in st.session_state:
        st.session_state.page = "home"

    for label,key in PAGES.items():
        is_active = st.session_state.page == key
        if st.button(label, key=f"nav_{key}", use_container_width=True):
            st.session_state.page = key
            st.rerun()

    st.markdown("<hr style='border-color:#1a3a5c;margin:14px 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align:center;font-size:0.78em;color:#7a9db5'>
      <span class='tech-tag'>TensorFlow</span><span class='tech-tag'>Keras</span><br><br>
      <span class='tech-tag'>scikit-learn</span><span class='tech-tag'>Plotly</span>
    </div>""", unsafe_allow_html=True)

page = st.session_state.page


# ══════════════════════════════════════════════════════════════════════════════
#  HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "home":
    st.markdown("""
    <div class='hero-banner'>
      <div class='hero-title'>🚗 AUTO-MPG PREDICTOR</div>
      <div class='hero-subtitle'>Fuel Efficiency Prediction using Artificial Neural Networks</div>
      <div class='hero-badges'>
        <span class='badge'>🧠 Deep Learning</span>
        <span class='badge'>📊 Regression</span>
        <span class='badge'>🔢 Multi-Layer ANN</span>
        <span class='badge'>🚘 Auto-MPG Dataset</span>
        <span class='badge'>⚡ TensorFlow / Keras</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    raw = load_and_preprocess()
    c1,c2,c3,c4 = st.columns(4)
    for col,(icon,val,lbl) in zip([c1,c2,c3,c4],[
        ("🚗",f"{len(raw)}","Total Samples"),("📐","9","Input Features"),
        ("🧠","3","Hidden Layers"),("⛽",f"{raw['mpg'].mean():.1f}","Avg MPG")]):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-icon'>{icon}</div>"
                        f"<span class='metric-value'>{val}</span>"
                        f"<div class='metric-label'>{lbl}</div></div>",unsafe_allow_html=True)

    st.markdown("<div class='section-header'>📌 Project Overview</div>",unsafe_allow_html=True)
    cl,cr = st.columns([3,2])
    with cl:
        st.markdown("""<div class='info-card'><h4>🎯 OBJECTIVE</h4>
        <p style='color:#b0c8d9;line-height:1.7'>This project builds a
        <strong style='color:#00d4ff'>feedforward ANN</strong> to predict the
        <strong style='color:#00d4ff'>fuel efficiency (MPG)</strong> of automobiles based on
        their technical specifications. The model learns complex non-linear relationships between
        vehicle attributes and fuel consumption — outperforming traditional linear methods.</p></div>""",
        unsafe_allow_html=True)
    with cr:
        st.markdown("""<div class='info-card'><h4>📦 DATASET</h4>
        <p style='color:#b0c8d9;font-size:0.9em;line-height:1.9'>
        • <b style='color:#00d4ff'>Source:</b> UCI ML Repository<br>
        • <b style='color:#00d4ff'>Records:</b> 392 vehicles<br>
        • <b style='color:#00d4ff'>Target:</b> MPG (continuous)<br>
        • <b style='color:#00d4ff'>Era:</b> 1970s–1980s<br>
        • <b style='color:#00d4ff'>Origins:</b> USA, Europe, Asia</p></div>""",
        unsafe_allow_html=True)

    st.markdown("<div class='section-header'>🔄 ML Pipeline</div>",unsafe_allow_html=True)
    steps = ["Load Data","EDA & Viz","Preprocess","Build ANN","Train","Evaluate","Predict"]
    html = "<div class='pipeline-container'>"
    for i,s in enumerate(steps):
        html += f"<div class='pipeline-step'><div class='step-num'>0{i+1}</div><div class='step-title'>{s}</div></div>"
        if i < len(steps)-1:
            html += "<div class='pipeline-arrow'>→</div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>🔢 Feature Description</div>",unsafe_allow_html=True)
    df_feat = pd.DataFrame({
        "Feature":["🔧 cylinders","📐 displacement","⚡ horsepower","⚖️ weight",
                   "🏎️ acceleration","📅 model_year","🌍 UK/Europe/USA"],
        "Type":["Integer","Float","Float","Float","Float","Integer","Binary (One-Hot)"],
        "Description":[
            "Number of engine cylinders (4, 6, or 8)",
            "Engine displacement in cubic inches",
            "Engine power output in horsepower",
            "Vehicle weight in pounds",
            "0–60 mph time in seconds",
            "Year of manufacture (70–82)",
            "Country/region of manufacture"
        ]
    })
    st.dataframe(df_feat, use_container_width=True, hide_index=True)
    st.markdown("""<div style='text-align:center;margin-top:28px;color:#7a9db5;font-size:0.85em'>
    Use the <strong style='color:#00d4ff'>sidebar navigation</strong> to explore the full project →
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "dataset":
    st.markdown("<div class='hero-title' style='font-size:1.8em;margin-bottom:8px'>📊 Dataset Explorer</div>",unsafe_allow_html=True)
    st.markdown("<p style='color:#7a9db5'>Explore, filter and export the Auto-MPG dataset.</p>",unsafe_allow_html=True)

    with st.spinner("Loading dataset..."):
        X_train,X_test,y_train,y_test,sX,sy,feat_names,raw = get_processed_data()

    c1,c2,c3,c4 = st.columns(4)
    for col,(icon,val,lbl) in zip([c1,c2,c3,c4],[
        ("📋",f"{raw.shape[0]}","Rows"),("📐",f"{raw.shape[1]}","Columns"),
        ("🎯",f"{raw['mpg'].min():.0f}–{raw['mpg'].max():.0f}","MPG Range"),
        ("✅","0","Missing Values")]):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-icon'>{icon}</div>"
                        f"<span class='metric-value'>{val}</span>"
                        f"<div class='metric-label'>{lbl}</div></div>",unsafe_allow_html=True)

    st.markdown("<div class='section-header'>🔍 Filter & Browse</div>",unsafe_allow_html=True)
    fc1,fc2,fc3 = st.columns(3)
    with fc1:
        mpg_r = st.slider("MPG Range",float(raw['mpg'].min()),float(raw['mpg'].max()),
                           (float(raw['mpg'].min()),float(raw['mpg'].max())))
    with fc2:
        cyl_opts = sorted(raw['cylinders'].unique().tolist())
        sel_cyl  = st.multiselect("Cylinders",cyl_opts,default=cyl_opts)
    with fc3:
        n_rows = st.slider("Rows to show",10,len(raw),60)

    filtered = raw[(raw['mpg']>=mpg_r[0])&(raw['mpg']<=mpg_r[1])&(raw['cylinders'].isin(sel_cyl))].head(n_rows)
    st.info(f"Showing **{len(filtered)}** of **{len(raw)}** records")
    st.dataframe(filtered.style.background_gradient(cmap='Blues'), use_container_width=True)

    st.markdown("<div class='section-header'>📈 Descriptive Statistics</div>",unsafe_allow_html=True)
    st.dataframe(raw.describe().T.style.background_gradient(cmap='coolwarm'), use_container_width=True)

    st.markdown("<div class='section-header'>✂️ Train / Test Split</div>",unsafe_allow_html=True)
    ca,cb = st.columns(2)
    with ca:
        fig = go.Figure(go.Pie(
            labels=['Train (80%)','Test (20%)'], values=[len(X_train),len(X_test)],
            hole=0.55, marker_colors=['#0066ff','#00d4ff'],
        ))
        fig.update_layout(title='Dataset Split',**PL)
        st.plotly_chart(fig,use_container_width=True)
    with cb:
        st.markdown(f"""<div class='info-card' style='margin-top:30px'>
        <h4>SPLIT DETAILS</h4>
        <p style='color:#b0c8d9;font-size:0.9em;line-height:1.9'>
        • <b style='color:#0066ff'>Train samples:</b> {len(X_train)}<br>
        • <b style='color:#00d4ff'>Test samples:</b> {len(X_test)}<br>
        • <b style='color:#00d4ff'>Split ratio:</b> 80 : 20<br>
        • <b style='color:#00d4ff'>Random state:</b> 42<br>
        • <b style='color:#00d4ff'>Normalization:</b> StandardScaler (Z-score)
        </p></div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>💾 Export</div>",unsafe_allow_html=True)
    buf = io.StringIO()
    raw.to_csv(buf,index=False)
    st.download_button("⬇️  Download Processed Dataset (CSV)", buf.getvalue(),
                       "auto_mpg_processed.csv","text/csv")


# ══════════════════════════════════════════════════════════════════════════════
#  EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "eda":
    st.markdown("<div class='hero-title' style='font-size:1.8em;margin-bottom:8px'>🔬 EDA & Visualizations</div>",unsafe_allow_html=True)
    st.markdown("<p style='color:#7a9db5'>Deep dive into distributions, correlations, and feature relationships.</p>",unsafe_allow_html=True)

    with st.spinner("Loading data..."):
        _,_,_,_,_,_,_,raw = get_processed_data()

    num_cols = ['mpg','cylinders','displacement','horsepower','weight','acceleration','model_year']
    t1,t2,t3,t4,t5 = st.tabs(["📊 Distributions","🔗 Correlations","🎯 Target Analysis","🌍 Origin Analysis","📉 Feature vs MPG"])

    with t1:
        st.markdown("<div class='section-header'>Feature Distributions</div>",unsafe_allow_html=True)
        fig = make_subplots(rows=3,cols=3,subplot_titles=num_cols)
        for i,col in enumerate(num_cols):
            r,c = divmod(i,3)
            fig.add_trace(go.Histogram(x=raw[col],name=col,marker_color=C[i%len(C)],opacity=0.8),row=r+1,col=c+1)
        fig.update_layout(height=620,showlegend=False,title_text="Feature Distributions",**PL)
        st.plotly_chart(fig,use_container_width=True)

    with t2:
        corr = raw[num_cols].corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns.tolist(), y=corr.columns.tolist(),
            colorscale='RdBu', zmid=0,
            text=np.round(corr.values,2), texttemplate='%{text}',
            textfont=dict(size=11,color='white'),
        ))
        fig.update_layout(title='Pearson Correlation Heatmap',height=480,**PL)
        st.plotly_chart(fig,use_container_width=True)

        mpg_corr = corr['mpg'].drop('mpg').sort_values()
        bars_c = ['#ff4444' if v<0 else '#00d4ff' for v in mpg_corr.values]
        fig2 = go.Figure(go.Bar(x=mpg_corr.values, y=mpg_corr.index.tolist(), orientation='h',
                                 marker_color=bars_c, text=[f"{v:.3f}" for v in mpg_corr.values],
                                 textposition='outside', textfont=dict(color='white')))
        fig2.update_layout(title='Feature Correlation with MPG',height=320,**PL)
        st.plotly_chart(fig2,use_container_width=True)

    with t3:
        ca,cb = st.columns(2)
        with ca:
            fig = go.Figure(go.Histogram(x=raw['mpg'],marker_color='#00d4ff',opacity=0.8,nbinsx=30))
            fig.update_layout(title='MPG Distribution',xaxis_title='MPG',yaxis_title='Count',**PL)
            st.plotly_chart(fig,use_container_width=True)
        with cb:
            fig2 = go.Figure(go.Box(y=raw['mpg'],marker_color='#0066ff',line_color='#00d4ff',
                                     boxpoints='outliers',fillcolor='rgba(0,102,255,0.2)'))
            fig2.update_layout(title='MPG Box Plot',yaxis_title='MPG',**PL)
            st.plotly_chart(fig2,use_container_width=True)

        fig3 = go.Figure()
        for i,cyl in enumerate(sorted(raw['cylinders'].unique())):
            sub = raw[raw['cylinders']==cyl]['mpg']
            fig3.add_trace(go.Violin(y=sub,name=f'{int(cyl)} cyl',
                                      line_color=C[i%len(C)],
                                      fillcolor=f'rgba(0,100,200,0.15)',
                                      box_visible=True,meanline_visible=True))
        fig3.update_layout(title='MPG by Number of Cylinders',yaxis_title='MPG',**PL)
        st.plotly_chart(fig3,use_container_width=True)

    with t4:
        origin_lbl = []
        for _,row in raw.iterrows():
            if row['UK']==1: origin_lbl.append('Asia')
            elif row['Europe']==2: origin_lbl.append('Europe')
            else: origin_lbl.append('USA')
        raw2 = raw.copy()
        raw2['origin_label'] = origin_lbl

        ca,cb = st.columns(2)
        with ca:
            vc = raw2['origin_label'].value_counts()
            fig = go.Figure(go.Pie(labels=vc.index.tolist(),values=vc.values.tolist(),
                                    hole=0.4,marker_colors=['#00d4ff','#0066ff','#7b2fff']))
            fig.update_layout(title='Cars by Origin',**PL)
            st.plotly_chart(fig,use_container_width=True)
        with cb:
            avg_mpg = raw2.groupby('origin_label')['mpg'].mean().reset_index()
            fig2 = go.Figure(go.Bar(x=avg_mpg['origin_label'],y=avg_mpg['mpg'],
                                     marker_color=['#00d4ff','#0066ff','#7b2fff'],
                                     text=[f"{v:.1f}" for v in avg_mpg['mpg']],
                                     textposition='outside',textfont=dict(color='white')))
            fig2.update_layout(title='Average MPG by Origin',yaxis_title='Avg MPG',**PL)
            st.plotly_chart(fig2,use_container_width=True)

        yearly = raw.groupby('model_year')['mpg'].mean().reset_index()
        fig3 = go.Figure(go.Scatter(
            x=yearly['model_year']+1900, y=yearly['mpg'], mode='lines+markers',
            line=dict(color='#00d4ff',width=3),
            marker=dict(color='#0066ff',size=8,line=dict(color='#00d4ff',width=2)),
            fill='tozeroy', fillcolor='rgba(0,212,255,0.08)'
        ))
        fig3.update_layout(title='Average MPG Trend Over Model Years',
                            xaxis_title='Year',yaxis_title='Avg MPG',**PL)
        st.plotly_chart(fig3,use_container_width=True)

    with t5:
        feat_sel = st.selectbox("Select feature to plot against MPG:",
                                 ['cylinders','displacement','horsepower','weight','acceleration','model_year'])
        raw3 = raw.copy()
        raw3['origin_label'] = origin_lbl
        fig = px.scatter(raw3,x=feat_sel,y='mpg',color='origin_label',
                          color_discrete_sequence=['#00d4ff','#0066ff','#7b2fff'],
                          opacity=0.75,trendline='ols',trendline_color_override='#ff6b35',
                          title=f'{feat_sel.title()} vs MPG',labels={'mpg':'MPG'})
        fig.update_layout(**PL,height=450)
        fig.update_traces(marker=dict(size=7,line=dict(width=0.5,color='white')))
        st.plotly_chart(fig,use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "architecture":
    st.markdown("<div class='hero-title' style='font-size:1.8em;margin-bottom:8px'>🧠 Model Architecture</div>",unsafe_allow_html=True)
    st.markdown("<p style='color:#7a9db5'>Feedforward ANN designed for regression on tabular data.</p>",unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Network Diagram</div>",unsafe_allow_html=True)

    # Build SVG-like network diagram with plotly
    fig = go.Figure()
    layer_info = [
        ("INPUT",  "#ff6b35", [9],    "9 Features"),
        ("HIDDEN 1","#0066ff",[16],   "16 units\nReLU"),
        ("HIDDEN 2","#00d4ff",[16],   "16 units\nReLU"),
        ("HIDDEN 3","#7b2fff",[16],   "16 units\nReLU"),
        ("OUTPUT",  "#00ff99",[1],    "MPG\nLinear"),
    ]
    xs = [0.1, 0.3, 0.5, 0.7, 0.9]
    max_nodes = 8
    node_shapes = []
    for li,(lname,col,units,lbl) in enumerate(layer_info):
        n = min(units[0], max_nodes)
        ys = np.linspace(0.1,0.9,n)
        for y in ys:
            fig.add_shape(type="circle",x0=xs[li]-0.025,y0=y-0.04,
                           x1=xs[li]+0.025,y1=y+0.04,
                           fillcolor=f"rgba({int(col[1:3],16)},{int(col[3:5],16)},{int(col[5:7],16)},0.25)",
                           line_color=col,line_width=2)
        if units[0] > max_nodes:
            fig.add_annotation(x=xs[li],y=0.03,text=f"({units[0]} total)",
                                showarrow=False,font=dict(color=col,size=9))
        # connections to next layer (sample)
        if li < len(layer_info)-1:
            n_next = min(layer_info[li+1][2][0], max_nodes)
            ys_next = np.linspace(0.1,0.9,n_next)
            for y in ys:
                for yn in ys_next:
                    fig.add_shape(type="line",x0=xs[li]+0.025,y0=y,
                                   x1=xs[li+1]-0.025,y1=yn,
                                   line=dict(color='rgba(0,212,255,0.07)',width=0.8))
        fig.add_annotation(x=xs[li],y=1.0,text=f"<b>{lname}</b>",
                            showarrow=False,font=dict(color=col,size=10,family='Orbitron'))
        fig.add_annotation(x=xs[li],y=-0.06,text=lbl.replace('\n','<br>'),
                            showarrow=False,font=dict(color='#7a9db5',size=9),align='center')

    fig.update_layout(height=380,showlegend=False,
                       paper_bgcolor='rgba(13,31,60,0.7)',
                       plot_bgcolor='rgba(13,31,60,0.7)',
                       xaxis=dict(visible=False,range=[-0.05,1.05]),
                       yaxis=dict(visible=False,range=[-0.15,1.12]),
                       margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig,use_container_width=True)

    st.markdown("<div class='section-header'>Layer Configuration</div>",unsafe_allow_html=True)
    df_layers = pd.DataFrame({
        "Layer":["Input","Dense 1","Dense 2","Dense 3","Output"],
        "Units":[9,16,16,16,1],
        "Activation":["—","ReLU","ReLU","ReLU","Linear (None)"],
        "Trainable Params":["—","160","272","272","17"],
        "Role":["Feature input","Feature extraction","Pattern recognition","High-level abstraction","MPG output"]
    })
    st.dataframe(df_layers, use_container_width=True, hide_index=True)

    c1,c2 = st.columns(2)
    with c1:
        st.markdown("""<div class='info-card'><h4>⚙️ ARCHITECTURE</h4>
        <p style='color:#b0c8d9;font-size:0.9em;line-height:1.9'>
        • <b style='color:#00d4ff'>Type:</b> Feedforward ANN (Sequential)<br>
        • <b style='color:#00d4ff'>Hidden Layers:</b> 3<br>
        • <b style='color:#00d4ff'>Units per Layer:</b> 16<br>
        • <b style='color:#00d4ff'>Activation:</b> ReLU (hidden), Linear (output)<br>
        • <b style='color:#00d4ff'>Total Params:</b> ~721</p></div>""",unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='info-card'><h4>🏋️ TRAINING CONFIG</h4>
        <p style='color:#b0c8d9;font-size:0.9em;line-height:1.9'>
        • <b style='color:#00d4ff'>Loss:</b> Mean Squared Error (MSE)<br>
        • <b style='color:#00d4ff'>Optimizer:</b> Adam<br>
        • <b style='color:#00d4ff'>Max Epochs:</b> 500<br>
        • <b style='color:#00d4ff'>Batch Size:</b> 32<br>
        • <b style='color:#00d4ff'>Callbacks:</b> EarlyStopping + ReduceLROnPlateau</p></div>""",unsafe_allow_html=True)

    st.markdown("<div class='section-header'>🔄 Preprocessing Pipeline</div>",unsafe_allow_html=True)
    st.markdown("""<div class='info-card'><h4>STEPS</h4>
    <ol style='color:#b0c8d9;font-size:0.9em;line-height:2.1'>
      <li>Handle missing values in <code style='color:#00d4ff'>horsepower</code> (replace '?')</li>
      <li>Drop non-numeric <code style='color:#00d4ff'>car name</code> column</li>
      <li>One-hot encode <code style='color:#00d4ff'>origin</code> → UK / Europe / USA</li>
      <li>Apply <b style='color:#00d4ff'>StandardScaler</b> to all features (Z-score)</li>
      <li>Apply separate <b style='color:#00d4ff'>StandardScaler</b> to target (MPG)</li>
      <li>80/20 train-test split (random_state=42)</li>
    </ol></div>""",unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HYPERPARAMETER TUNING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "training":
    st.markdown("<div class='hero-title' style='font-size:1.8em;margin-bottom:8px'>⚙️ Hyperparameter Tuning</div>",unsafe_allow_html=True)
    st.markdown("<p style='color:#7a9db5'>Configure and retrain the ANN with custom hyperparameters.</p>",unsafe_allow_html=True)

    st.markdown("<div class='section-header'>🔧 Model Configuration</div>",unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1:
        hidden_units = st.select_slider("Units per Hidden Layer",[8,16,32,64,128],value=16)
        n_layers     = st.slider("Number of Hidden Layers",1,5,3)
    with c2:
        activation   = st.selectbox("Activation Function",['relu','tanh','sigmoid','swish','gelu'])
        optimizer    = st.selectbox("Optimizer",['adam','rmsprop','sgd','adamw'])
    with c3:
        dropout_rate = st.slider("Dropout Rate",0.0,0.5,0.0,0.05)
        max_epochs   = st.slider("Max Epochs",100,1000,500,100)

    total_params = 9*hidden_units+hidden_units
    for _ in range(n_layers-1): total_params += hidden_units*hidden_units+hidden_units
    total_params += hidden_units+1

    mc1,mc2,mc3 = st.columns(3)
    for col,(icon,val,lbl) in zip([mc1,mc2,mc3],[
        ("🔢",f"~{total_params:,}","Est. Parameters"),
        ("⚡",activation.upper(),"Activation"),
        ("📦",f"{hidden_units}×{n_layers}","Architecture")]):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-icon'>{icon}</div>"
                        f"<span class='metric-value' style='font-size:1.4em'>{val}</span>"
                        f"<div class='metric-label'>{lbl}</div></div>",unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1a3a5c;margin:20px 0'>",unsafe_allow_html=True)

    if st.button("🚀  TRAIN MODEL", use_container_width=True):
        X_train,X_test,y_train,y_test,sX,sy,_,_ = get_processed_data()
        model = build_model(X_train.shape[1],hidden_units,n_layers,activation,optimizer,dropout_rate)

        pb  = st.progress(0)
        txt = st.empty()
        chart_ph = st.empty()
        loss_h, val_h = [], []

        class LiveCB(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                loss_h.append(logs.get('loss',0))
                val_h.append(logs.get('val_loss',0))
                pb.progress(min(int((epoch+1)/max_epochs*100),100))
                txt.markdown(f"<p style='color:#7a9db5'>Epoch {epoch+1} | "
                             f"Loss: <b style='color:#00d4ff'>{logs.get('loss',0):.4f}</b> | "
                             f"Val Loss: <b style='color:#0066ff'>{logs.get('val_loss',0):.4f}</b></p>",
                             unsafe_allow_html=True)
                if (epoch+1)%25==0 and len(loss_h)>2:
                    f = go.Figure()
                    f.add_trace(go.Scatter(y=loss_h,mode='lines',name='Train',line=dict(color='#00d4ff',width=2)))
                    f.add_trace(go.Scatter(y=val_h,mode='lines',name='Val',line=dict(color='#ff6b35',width=2)))
                    f.update_layout(title='Live Loss',height=280,**PL)
                    chart_ph.plotly_chart(f,use_container_width=True)

        cb_list = [
            callbacks.EarlyStopping(monitor='val_loss',patience=25,restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.2,patience=10,min_lr=1e-5),
            LiveCB()
        ]
        history = model.fit(X_train,y_train,epochs=max_epochs,validation_split=0.1,
                            callbacks=cb_list,verbose=0,batch_size=32)
        pb.progress(100)

        fig = go.Figure()
        fig.add_trace(go.Scatter(y=history.history['loss'],mode='lines',name='Train Loss',line=dict(color='#00d4ff',width=2.5)))
        fig.add_trace(go.Scatter(y=history.history['val_loss'],mode='lines',name='Val Loss',line=dict(color='#ff6b35',width=2.5,dash='dash')))
        fig.update_layout(title='Training & Validation Loss',xaxis_title='Epoch',yaxis_title='MSE',height=380,**PL)
        chart_ph.plotly_chart(fig,use_container_width=True)

        p_sc  = model.predict(X_test,verbose=0)
        preds = sy.inverse_transform(p_sc).flatten()
        actual= sy.inverse_transform(y_test.reshape(-1,1)).flatten()

        mse=mean_squared_error(actual,preds); rmse=np.sqrt(mse)
        mae=mean_absolute_error(actual,preds); r2=r2_score(actual,preds)

        st.markdown("<div class='section-header'>📊 Results</div>",unsafe_allow_html=True)
        rm1,rm2,rm3,rm4 = st.columns(4)
        for col,(icon,val,lbl) in zip([rm1,rm2,rm3,rm4],[
            ("📉",f"{mse:.3f}","MSE"),("📏",f"{rmse:.3f}","RMSE"),
            ("📐",f"{mae:.3f}","MAE"),("🎯",f"{r2:.4f}","R² Score")]):
            with col:
                st.markdown(f"<div class='metric-card'><div class='metric-icon'>{icon}</div>"
                            f"<span class='metric-value' style='font-size:1.4em'>{val}</span>"
                            f"<div class='metric-label'>{lbl}</div></div>",unsafe_allow_html=True)
        st.success(f"✅ Done! R² = {r2:.4f} | RMSE = {rmse:.3f} MPG | Epochs = {len(history.history['loss'])}")
    else:
        st.info("👆 Configure the model above and press **TRAIN MODEL** to start training.")
        with st.expander("📈 View default model training curves"):
            with st.spinner("Loading default model..."):
                _,history = get_trained_model()
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=history.history['loss'],mode='lines',name='Train Loss',line=dict(color='#00d4ff',width=2.5)))
            fig.add_trace(go.Scatter(y=history.history['val_loss'],mode='lines',name='Val Loss',line=dict(color='#ff6b35',width=2,dash='dash')))
            fig.update_layout(title='Default Model – Loss Curves',xaxis_title='Epoch',yaxis_title='MSE',**PL)
            st.plotly_chart(fig,use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "evaluation":
    st.markdown("<div class='hero-title' style='font-size:1.8em;margin-bottom:8px'>📈 Model Evaluation</div>",unsafe_allow_html=True)
    st.markdown("<p style='color:#7a9db5'>Comprehensive performance analysis of the trained ANN.</p>",unsafe_allow_html=True)

    with st.spinner("Running evaluation..."):
        X_train,X_test,y_train,y_test,sX,sy,feat_names,raw = get_processed_data()
        model,history = get_trained_model()

    p_sc   = model.predict(X_test,verbose=0)
    preds  = sy.inverse_transform(p_sc).flatten()
    actual = sy.inverse_transform(y_test.reshape(-1,1)).flatten()
    errors = preds-actual

    mse=mean_squared_error(actual,preds); rmse=np.sqrt(mse)
    mae=mean_absolute_error(actual,preds); r2=r2_score(actual,preds)
    mape=np.mean(np.abs(errors/actual))*100

    c1,c2,c3,c4,c5 = st.columns(5)
    for col,(icon,val,lbl,clr) in zip([c1,c2,c3,c4,c5],[
        ("🎯",f"{r2:.4f}","R² Score","#00ff99"),("📉",f"{mse:.3f}","MSE","#00d4ff"),
        ("📏",f"{rmse:.3f}","RMSE","#0066ff"),("📐",f"{mae:.3f}","MAE","#7b2fff"),
        ("📊",f"{mape:.1f}%","MAPE","#ff6b35")]):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-icon'>{icon}</div>"
                        f"<span class='metric-value' style='font-size:1.3em;color:{clr}'>{val}</span>"
                        f"<div class='metric-label'>{lbl}</div></div>",unsafe_allow_html=True)

    t1,t2,t3,t4 = st.tabs(["📈 Training History","🎯 Actual vs Predicted","📊 Error Analysis","📉 Residuals"])

    with t1:
        ca,cb = st.columns(2)
        with ca:
            f=go.Figure()
            f.add_trace(go.Scatter(y=history.history['loss'],mode='lines',name='Train Loss',line=dict(color='#00d4ff',width=2.5)))
            f.add_trace(go.Scatter(y=history.history['val_loss'],mode='lines',name='Val Loss',line=dict(color='#ff6b35',width=2,dash='dash')))
            f.update_layout(title='MSE Loss Curve',xaxis_title='Epoch',yaxis_title='Loss',**PL)
            st.plotly_chart(f,use_container_width=True)
        with cb:
            f2=go.Figure()
            f2.add_trace(go.Scatter(y=history.history['mae'],mode='lines',name='Train MAE',line=dict(color='#7b2fff',width=2.5)))
            f2.add_trace(go.Scatter(y=history.history['val_mae'],mode='lines',name='Val MAE',line=dict(color='#00ff99',width=2,dash='dash')))
            f2.update_layout(title='MAE History',xaxis_title='Epoch',yaxis_title='MAE',**PL)
            st.plotly_chart(f2,use_container_width=True)
        st.markdown(f"""<div class='info-card'><h4>🏁 TRAINING SUMMARY</h4>
        <p style='color:#b0c8d9;font-size:0.9em'>
        • <b style='color:#00d4ff'>Total epochs:</b> {len(history.history['loss'])}<br>
        • <b style='color:#00d4ff'>Final train loss:</b> {history.history['loss'][-1]:.4f}<br>
        • <b style='color:#00d4ff'>Final val loss:</b> {history.history['val_loss'][-1]:.4f}<br>
        • <b style='color:#00d4ff'>Early stopping triggered:</b> {'Yes' if len(history.history['loss'])<500 else 'No'}
        </p></div>""",unsafe_allow_html=True)

    with t2:
        ca,cb = st.columns(2)
        with ca:
            mn,mx = min(actual.min(),preds.min()),max(actual.max(),preds.max())
            f=go.Figure()
            f.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode='lines',name='Perfect',line=dict(color='#ff6b35',width=2,dash='dash')))
            f.add_trace(go.Scatter(x=actual,y=preds,mode='markers',name='Predictions',
                                    marker=dict(color='#00d4ff',size=7,opacity=0.7,line=dict(color='white',width=0.5))))
            f.update_layout(title='Actual vs Predicted MPG',xaxis_title='Actual MPG',yaxis_title='Predicted MPG',**PL)
            st.plotly_chart(f,use_container_width=True)
        with cb:
            rdf = pd.DataFrame({'Actual':actual,'Predicted':preds,'Error':errors,'AbsError':np.abs(errors)}).head(30)
            f2=go.Figure()
            f2.add_trace(go.Bar(x=list(range(30)),y=rdf['Actual'],name='Actual',marker_color='#0066ff',opacity=0.8))
            f2.add_trace(go.Bar(x=list(range(30)),y=rdf['Predicted'],name='Predicted',marker_color='#00d4ff',opacity=0.8))
            f2.update_layout(title='First 30: Actual vs Predicted',barmode='group',
                              xaxis_title='Sample',yaxis_title='MPG',**PL)
            st.plotly_chart(f2,use_container_width=True)

    with t3:
        ca,cb = st.columns(2)
        with ca:
            f=go.Figure(go.Histogram(x=errors,nbinsx=25,marker_color='#7b2fff',opacity=0.8))
            f.add_vline(x=0,line_color='#ff6b35',line_dash='dash',annotation_text='Zero Error',annotation_font_color='#ff6b35')
            f.update_layout(title='Error Distribution',xaxis_title='Error (Pred - Actual)',yaxis_title='Count',**PL)
            st.plotly_chart(f,use_container_width=True)
        with cb:
            ae=np.abs(errors)
            bins=[0,1,2,3,5,100]; lbls=['< 1','1–2','2–3','3–5','> 5']
            bcounts=[np.sum((ae>=bins[i])&(ae<bins[i+1])) for i in range(len(lbls))]
            f2=go.Figure(go.Bar(x=lbls,y=bcounts,
                                 marker_color=['#00ff99','#00d4ff','#0066ff','#7b2fff','#ff4444'],
                                 text=bcounts,textposition='outside',textfont=dict(color='white')))
            f2.update_layout(title='Error Magnitude Buckets',xaxis_title='|Error| (MPG)',yaxis_title='Count',**PL)
            st.plotly_chart(f2,use_container_width=True)

        w2=np.mean(np.abs(errors)<=2)*100; w3=np.mean(np.abs(errors)<=3)*100
        st.markdown(f"""<div style='display:flex;gap:16px;flex-wrap:wrap;margin-top:10px'>
        <div class='metric-card' style='flex:1'><span class='metric-value' style='color:#00ff99'>{w2:.1f}%</span>
        <div class='metric-label'>Within ±2 MPG</div></div>
        <div class='metric-card' style='flex:1'><span class='metric-value' style='color:#00d4ff'>{w3:.1f}%</span>
        <div class='metric-label'>Within ±3 MPG</div></div>
        <div class='metric-card' style='flex:1'><span class='metric-value' style='color:#0066ff'>{np.mean(errors):.4f}</span>
        <div class='metric-label'>Mean Bias</div></div>
        </div>""",unsafe_allow_html=True)

    with t4:
        ca,cb = st.columns(2)
        with ca:
            f=go.Figure(go.Scatter(x=preds,y=errors,mode='markers',
                                    marker=dict(color=errors,colorscale='RdBu',size=7,opacity=0.75,
                                                colorbar=dict(title='Error'),
                                                line=dict(color='white',width=0.3))))
            f.add_hline(y=0,line_color='#ff6b35',line_dash='dash')
            f.update_layout(title='Residuals vs Predicted',xaxis_title='Predicted MPG',yaxis_title='Residual',**PL)
            st.plotly_chart(f,use_container_width=True)
        with cb:
            se=np.sort(errors); n=len(se)
            theo=np.linspace(-3,3,n)
            f2=go.Figure()
            f2.add_trace(go.Scatter(x=theo,y=se,mode='markers',
                                     marker=dict(color='#00d4ff',size=6,opacity=0.7),name='Q-Q'))
            f2.add_trace(go.Scatter(x=[-3,3],y=[-3*se.std(),3*se.std()],mode='lines',
                                     name='Reference',line=dict(color='#ff6b35',dash='dash')))
            f2.update_layout(title='Q-Q Plot (Residuals)',xaxis_title='Theoretical Quantiles',
                              yaxis_title='Sample Quantiles',**PL)
            st.plotly_chart(f2,use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  LIVE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "prediction":
    st.markdown("<div class='hero-title' style='font-size:1.8em;margin-bottom:8px'>🔮 Live MPG Prediction</div>",unsafe_allow_html=True)
    st.markdown("<p style='color:#7a9db5'>Enter your car's specifications for an instant fuel efficiency prediction.</p>",unsafe_allow_html=True)

    with st.spinner("Loading model..."):
        _,_,_,_,sX,sy,_,raw = get_processed_data()
        model,_ = get_trained_model()

    t_manual,t_examples = st.tabs(["✍️ Manual Input","📋 Vehicle Presets"])

    with t_manual:
        st.markdown("<div class='section-header'>🚗 Car Specifications</div>",unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        with c1:
            cylinders    = st.select_slider("🔧 Cylinders",[4,6,8],value=4)
            displacement = st.slider("📐 Displacement (cu. in.)",60.0,460.0,130.0,5.0)
            horsepower   = st.slider("⚡ Horsepower",40,230,90)
        with c2:
            weight       = st.slider("⚖️ Weight (lbs)",1500,5500,2500,50)
            acceleration = st.slider("🏎️ Acceleration (0–60 sec)",8.0,25.0,16.0,0.5)
            model_year   = st.slider("📅 Model Year",70,82,78)
        with c3:
            origin_ch = st.radio("🌍 Origin",["🇯🇵 Asia (Japan/Korea)","🇪🇺 Europe","🇺🇸 USA"],index=2)
            uk_v     = 1 if "Asia"   in origin_ch else 0
            europe_v = 2 if "Europe" in origin_ch else 0
            usa_v    = 3 if "USA"    in origin_ch else 0
            st.markdown("""<div class='info-card' style='margin-top:12px'><h4>💡 TIPS</h4>
            <p style='color:#b0c8d9;font-size:0.82em;line-height:1.8'>
            • Lower weight → higher MPG<br>
            • Fewer cylinders → better efficiency<br>
            • Later model years tend to be more efficient<br>
            • European/Asian cars had better MPG historically
            </p></div>""",unsafe_allow_html=True)

        if st.button("⚡  PREDICT MPG", use_container_width=True):
            inp  = np.array([[cylinders,displacement,horsepower,weight,acceleration,model_year,uk_v,europe_v,usa_v]])
            inp_s = sX.transform(inp)
            pred  = sy.inverse_transform(model.predict(inp_s,verbose=0))[0][0]

            if   pred>=35: eff,ec,ed="🌿 Excellent","#00ff99","Outstanding fuel economy!"
            elif pred>=25: eff,ec,ed="✅ Good","#00d4ff","Above average fuel economy."
            elif pred>=18: eff,ec,ed="⚠️ Average","#ffcc00","Typical fuel economy for its era."
            else:          eff,ec,ed="🔴 Low","#ff4444","High fuel consumption."

            st.markdown(f"""<div class='prediction-result'>
            <div style='font-size:0.85em;color:#7a9db5;letter-spacing:3px;text-transform:uppercase;margin-bottom:12px'>
              PREDICTED FUEL EFFICIENCY</div>
            <div class='prediction-value'>{pred:.2f}</div>
            <div style='color:#7a9db5;font-size:1em;margin-top:4px'>Miles Per Gallon (MPG)</div>
            <div style='margin-top:16px;font-size:1.05em;font-weight:600;color:{ec}'>{eff}</div>
            <div style='color:#7a9db5;font-size:0.9em;margin-top:4px'>{ed}</div>
            <hr style='border-color:#1a3a5c;margin:18px auto;width:60%'>
            <div style='display:flex;justify-content:center;gap:30px;flex-wrap:wrap'>
              <div style='text-align:center'>
                <div style='font-family:Orbitron,monospace;font-size:1.1em;color:#0066ff'>{pred*0.4251:.1f}</div>
                <div style='font-size:0.78em;color:#7a9db5'>km/L equivalent</div></div>
              <div style='text-align:center'>
                <div style='font-family:Orbitron,monospace;font-size:1.1em;color:#7b2fff'>{235.2/pred:.1f}</div>
                <div style='font-size:0.78em;color:#7a9db5'>L/100km equivalent</div></div>
              <div style='text-align:center'>
                <div style='font-family:Orbitron,monospace;font-size:1.1em;color:#00d4ff'>{raw['mpg'].mean():.1f}</div>
                <div style='font-size:0.78em;color:#7a9db5'>Dataset avg MPG</div></div>
            </div></div>""",unsafe_allow_html=True)

            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred,
                delta={'reference':raw['mpg'].mean(),'relative':False,'font':{'color':'white'}},
                gauge={'axis':{'range':[5,50],'tickfont':{'color':'white'}},
                       'bar':{'color':ec},
                       'steps':[{'range':[5,18],'color':'rgba(255,68,68,0.12)'},
                                 {'range':[18,25],'color':'rgba(255,204,0,0.12)'},
                                 {'range':[25,35],'color':'rgba(0,212,255,0.12)'},
                                 {'range':[35,50],'color':'rgba(0,255,153,0.12)'}],
                       'threshold':{'line':{'color':'#ff6b35','width':3},'thickness':0.75,
                                    'value':raw['mpg'].mean()}},
                number={'suffix':' MPG','font':{'color':ec,'size':26,'family':'Orbitron'}},
                title={'text':'Fuel Efficiency Gauge','font':{'color':'white','size':13}}
            ))
            fig.update_layout(height=290,paper_bgcolor='rgba(0,0,0,0)',font=dict(color='white'))
            st.plotly_chart(fig,use_container_width=True)

    with t_examples:
        st.markdown("<p style='color:#7a9db5'>Click any preset to get an instant prediction.</p>",unsafe_allow_html=True)
        presets = {
            "🚗 Compact Economy (1980)":  [4,98, 68, 2045,18.5,80,0,2,0],
            "🏎️ Muscle Car V8 (1970)":   [8,350,165,4274,12.0,70,0,0,3],
            "🚙 Mid-size Sedan (1975)":   [6,200,95, 3155,18.2,75,0,0,3],
            "🛻 Light Truck (1978)":      [8,318,140,3735,13.2,78,0,0,3],
            "🇯🇵 Japanese Import (1982)": [4,89, 62, 1845,15.3,82,1,0,0],
            "🇪🇺 European Hatch (1979)":  [4,105,75, 2200,17.0,79,0,2,0],
        }
        cols = st.columns(3)
        all_preds = {}
        for i,(name,vals) in enumerate(presets.items()):
            inp = np.array([vals])
            all_preds[name] = sy.inverse_transform(model.predict(sX.transform(inp),verbose=0))[0][0]

        for i,(name,mpg) in enumerate(all_preds.items()):
            with cols[i%3]:
                clr="#00ff99" if mpg>=30 else "#00d4ff" if mpg>=22 else "#ff4444"
                st.markdown(f"""<div class='metric-card'>
                <div style='font-size:0.85em;color:#7a9db5;margin-bottom:6px'>{name}</div>
                <span class='metric-value' style='color:{clr}'>{mpg:.1f}</span>
                <div class='metric-label'>MPG</div></div>""",unsafe_allow_html=True)

        st.markdown("<div class='section-header'>📊 Preset Comparison</div>",unsafe_allow_html=True)
        names=[n.split("(")[0].strip() for n in all_preds.keys()]
        mpgs=list(all_preds.values())
        bar_c=['#00ff99' if v>=30 else '#00d4ff' if v>=22 else '#ff4444' for v in mpgs]
        fig=go.Figure(go.Bar(x=names,y=mpgs,marker_color=bar_c,
                              text=[f"{v:.1f}" for v in mpgs],textposition='outside',
                              textfont=dict(color='white',size=13)))
        fig.add_hline(y=raw['mpg'].mean(),line_color='#ff6b35',line_dash='dash',
                       annotation_text=f"Avg: {raw['mpg'].mean():.1f} MPG",
                       annotation_font_color='#ff6b35')
        fig.update_layout(title='MPG Comparison – All Presets',
                           xaxis_title='Vehicle',yaxis_title='Predicted MPG',height=400,**PL)
        st.plotly_chart(fig,use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "about":
    st.markdown("<div class='hero-title' style='font-size:1.8em;margin-bottom:8px'>👤 About</div>",unsafe_allow_html=True)

    cl,cr = st.columns([1,2])
    with cl:
        st.markdown("""<div class='profile-card'>
        <div style='width:80px;height:80px;background:linear-gradient(135deg,#00d4ff,#0066ff,#7b2fff);
                    border-radius:50%;display:flex;align-items:center;justify-content:center;
                    font-size:2em;margin:0 auto 16px;border:2px solid rgba(0,212,255,0.4)'>🤖</div>
        <div style='font-family:Orbitron,monospace;font-size:1.1em;font-weight:700;color:#e8f4fd;margin-bottom:6px'>
          Hafsa Ibrahim</div>
        <div style='color:#00d4ff;font-size:0.9em;letter-spacing:1px;margin-bottom:18px'>
          AI & Machine Learning Engineer</div>
        <div style='color:#7a9db5;font-size:0.85em;line-height:1.7;margin-bottom:22px'>
          Passionate about building intelligent systems that solve real-world problems using
          deep learning and data science.</div>
        <div style='display:flex;flex-wrap:wrap;justify-content:center;gap:8px'>
          <a class='social-btn' href='https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/' target='_blank'>🔗 LinkedIn</a>
          <a class='social-btn' href='https://github.com/HafsaIbrahim5' target='_blank'>💻 GitHub</a>
        </div></div>""",unsafe_allow_html=True)

    with cr:
        st.markdown("""<div class='info-card'><h4>🎓 ABOUT THIS PROJECT</h4>
        <p style='color:#b0c8d9;line-height:1.8'>
        This application demonstrates the full lifecycle of an
        <b style='color:#00d4ff'>ANN regression project</b> — from raw data exploration
        to a deployed interactive web app. The Auto-MPG dataset provides real-world car
        specifications from the 1970s–80s to predict fuel efficiency (MPG).
        </p></div>""",unsafe_allow_html=True)

        st.markdown("""<div class='info-card' style='margin-top:14px'><h4>🛠️ TECH STACK</h4>
        <div>
          <span class='tech-tag'>Python 3.x</span><span class='tech-tag'>TensorFlow 2.x</span>
          <span class='tech-tag'>Keras</span><span class='tech-tag'>scikit-learn</span>
          <span class='tech-tag'>Pandas</span><span class='tech-tag'>NumPy</span>
          <span class='tech-tag'>Plotly</span><span class='tech-tag'>Streamlit</span>
        </div></div>""",unsafe_allow_html=True)

    st.markdown("<div class='section-header'>✨ App Features</div>",unsafe_allow_html=True)
    feats=[("📊","Dataset Explorer","Filter, visualize, and download the dataset"),
           ("🔬","Deep EDA","Correlations, distributions, origin analysis"),
           ("🧠","Architecture Diagram","Visual ANN with layer configuration"),
           ("⚙️","Hyperparameter Tuning","Train live with custom settings"),
           ("📈","Evaluation Suite","MSE, RMSE, MAE, R², residuals, Q-Q"),
           ("🔮","Live Prediction","Real-time MPG with gauge + unit conversion")]
    cols=st.columns(3)
    for i,(icon,title,desc) in enumerate(feats):
        with cols[i%3]:
            st.markdown(f"""<div class='info-card' style='min-height:110px'>
            <div style='font-size:1.6em;margin-bottom:6px'>{icon}</div>
            <h4 style='font-size:0.85em'>{title}</h4>
            <p style='color:#7a9db5;font-size:0.82em;line-height:1.6'>{desc}</p>
            </div>""",unsafe_allow_html=True)

    st.markdown("""<div class='info-card' style='margin-top:20px'><h4>📚 DATASET REFERENCE</h4>
    <p style='color:#b0c8d9;font-size:0.9em;line-height:1.8'>
    <b style='color:#00d4ff'>Dataset:</b> Auto-MPG Dataset &nbsp;|&nbsp;
    <b style='color:#00d4ff'>Source:</b>
    <a href='https://archive.ics.uci.edu/ml/datasets/auto+mpg' target='_blank' style='color:#0066ff'>
    UCI Machine Learning Repository</a><br>
    <b style='color:#00d4ff'>Records:</b> 398 (392 after cleaning) &nbsp;|&nbsp;
    <b style='color:#00d4ff'>Era:</b> 1970–1982 &nbsp;|&nbsp;
    <b style='color:#00d4ff'>Donor:</b> R. Quinlan (CMU)
    </p></div>""",unsafe_allow_html=True)

    st.markdown("""<hr style='border-color:#1a3a5c;margin:40px 0 20px'>
    <div style='text-align:center;color:#7a9db5;font-size:0.82em'>
      <div style='font-family:Orbitron,monospace;font-size:0.95em;margin-bottom:8px;
                  background:linear-gradient(135deg,#00d4ff,#0066ff,#7b2fff);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text'>
        AUTO-MPG ANN REGRESSION</div>
      Built with ❤️ using Streamlit & TensorFlow &nbsp;|&nbsp;
      <a href='https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/' target='_blank'
         style='color:#0066ff;text-decoration:none'>LinkedIn</a> &nbsp;|&nbsp;
      <a href='https://github.com/HafsaIbrahim5' target='_blank'
         style='color:#0066ff;text-decoration:none'>GitHub</a>
    </div>""",unsafe_allow_html=True)

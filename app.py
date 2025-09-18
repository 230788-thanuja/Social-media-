# app.py
# Light-Blue themed, fully self-contained Social Media Abuse Analysis dashboard
import streamlit as st
import pandas as pd
import numpy as np
import random
import plotly.express as px
from io import StringIO

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ---------- Theme definitions ----------
THEMES = {
    "🔹 Light Blue (Default)": {
        "bg": "#e9f4ff",
        "accent": "#2b8cff",
        "chart": px.colors.sequential.Blues
    },
    "🌸 Light Pink": {
        "bg": "#fff0f6",
        "accent": "#ff66b2",
        "chart": px.colors.sequential.Pinkyl
    },
    "🌿 Light Green": {
        "bg": "#f0fff4",
        "accent": "#2bbf7e",
        "chart": px.colors.sequential.Greens
    }
}

# ---------- Utility: build sample dataset ----------
def create_sample_df(n_each=240, days=5):
    english = [
        "You are so stupid","I hate you","This is disgusting","You're amazing","I will kill you",
        "Go away loser","Such a lovely day","You idiot","That was horrible","You are the best",
        "Shut up","I don't like your post","Fantastic work","You are ugly","What a dumb comment",
        "I respect you","That's a threat","Stop being rude","You make me sick","Great job"
    ]
    tamil = [
        "Nee romba kevalama pesura","Unakku nalla nadakkadhu","Nee oru loosu","Nan unai virumbala",
        "Nee romba azhaga iruka","Unaku oru thiruppum varum","Nee paavi","Nee onnum purinjuka maata",
        "Nee summa iru","Unaku santhosham","Nee periya mooditu","Unaku nasam varum",
        "Romba nalla seiyiruka","Nee periya thimiru","Nan unai nesikiren","Nee oru sirippu"
    ]

    def label_text(t: str):
        s = t.lower()
        if any(w in s for w in ["kill", "threat", "nasam"]):
            return "Threats"
        if any(w in s for w in ["hate", "paavi"]):
            return "Hate Speech"
        if any(w in s for w in ["disgusting", "horrible", "thimiru"]):
            return "Sexual Harassment"
        if any(w in s for w in ["stupid","idiot","loosu","ugly","fool","trash","shut up","kevalama","loser"]):
            return "Cyberbullying"
        return "No Abuse"

    data = []
    for _ in range(n_each):
        c = random.choice(english)
        data.append((c, label_text(c)))
    for _ in range(n_each):
        c = random.choice(tamil)
        data.append((c, label_text(c)))

    df = pd.DataFrame(data, columns=["comment_text", "Abuse_Type"])
    df["Platform"] = [random.choice(["Twitter","Instagram","Facebook","YouTube"]) for _ in range(len(df))]
    df["Day"] = [f"Day {random.randint(1,days)}" for _ in range(len(df))]
    return df

# ---------- Train model (cached) ----------
@st.cache_resource
def train_model(df):
    X = df["comment_text"]
    y = df["Abuse_Type"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42, stratify=y)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    return pipe, acc, report

# ---------- App setup ----------
st.set_page_config(page_title="Social Media Abuse Analysis", layout="wide", page_icon="📊")

# Sidebar: theme chooser
theme_key = st.sidebar.selectbox("🎨 Choose Theme", list(THEMES.keys()), index=0)
theme = THEMES[theme_key]

# Inject background color + accent CSS for visibility
st.markdown(f"""
    <style>
      .stApp {{ background: {theme['bg']}; }}
      .big-title {{ font-size:28px; font-weight:700; color: {theme['accent']}; }}
      .muted {{ color: #475569; }}
      .card {{ background: white; border-radius:12px; padding:12px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); }}
    </style>
""", unsafe_allow_html=True)

# Title + small description
st.markdown(f"<div class='big-title'>📊 Social Media Abuse Analysis Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='muted'>Realtime demo • 4 abuse categories • Live detector • Downloadable CSV</div>")

# ---------- Data & model ----------
df = create_sample_df()               # auto-generated dataset
model, model_acc, model_report = train_model(df)

# ---------- Sidebar controls (visible) ----------
st.sidebar.header("Controls & Model Info")
sel_platform = st.sidebar.selectbox("Platform", ["All"] + sorted(df["Platform"].unique()))
sel_day = st.sidebar.selectbox("Day", ["All"] + sorted(df["Day"].unique()))
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model accuracy (hold-out):** `{model_acc*100:.1f}%`")
with st.sidebar.expander("View classification report"):
    st.code(model_report, language="text")

# Apply filters
filtered = df.copy()
if sel_platform != "All":
    filtered = filtered[filtered["Platform"] == sel_platform]
if sel_day != "All":
    filtered = filtered[filtered["Day"] == sel_day]

# ---------- Top summary cards ----------
col1, col2, col3 = st.columns([1.5,1.2,1])
with col1:
    st.markdown("<div class='card'><h4>Total Comments</h4><h2>{:,}</h2></div>".format(len(df)), unsafe_allow_html=True)
with col2:
    abusive = df[df["Abuse_Type"] != "No Abuse"].shape[0]
    pct = abusive / len(df) * 100
    st.markdown(f"<div class='card'><h4>Abusive Comments</h4><h2>{abusive} <span class='muted'>({pct:.1f}%)</span></h2></div>", unsafe_allow_html=True)
with col3:
    st.markdown("<div class='card'><h4>Platforms</h4><h2>{}</h2></div>".format(df["Platform"].nunique()), unsafe_allow_html=True)

st.write("")  # spacing

# ---------- Charts (use plotly, colors based on theme) ----------
color_seq = theme["chart"]

# Abuse count by category
st.subheader("Abuse Count by Category")
cat_counts = filtered["Abuse_Type"].value_counts().reset_index()
cat_counts.columns = ["Abuse_Type","Count"]
if cat_counts.empty:
    st.info("No data for this filter.")
else:
    fig1 = px.bar(cat_counts, x="Abuse_Type", y="Count", color="Abuse_Type",
                  color_discrete_sequence=color_seq, text="Count", height=380)
    fig1.update_layout(margin=dict(t=30,b=20,l=20,r=20))
    st.plotly_chart(fig1, use_container_width=True)

# Trend over days
st.subheader("Abuse Trend Over Days")
trend = filtered.groupby(["Day","Abuse_Type"]).size().reset_index(name="Count")
if trend.empty:
    st.info("No trend data for this filter.")
else:
    fig2 = px.line(trend, x="Day", y="Count", color="Abuse_Type", markers=True,
                   color_discrete_sequence=color_seq, height=360)
    fig2.update_layout(margin=dict(t=30,b=20,l=20,r=20))
    st.plotly_chart(fig2, use_container_width=True)

# Platform distribution
st.subheader("Platform Distribution")
plat = filtered["Platform"].value_counts().reset_index()
plat.columns = ["Platform","Count"]
if plat.empty:
    st.info("No platform data for this filter.")
else:
    fig3 = px.pie(plat, names="Platform", values="Count", hole=0.45,
                  color_discrete_sequence=color_seq, height=340)
    fig3.update_layout(margin=dict(t=10,b=10,l=10,r=10))
    st.plotly_chart(fig3, use_container_width=True)

# ---------- Explore: table on a card ----------
st.subheader("Filtered Comments (preview)")
st.dataframe(filtered[["comment_text","Abuse_Type","Platform","Day"]].reset_index(drop=True).head(200), use_container_width=True)

# ---------- Live detector ----------
st.subheader("Live Comment Detector")
user_txt = st.text_input("Type a comment (English / Tamil mixed):")
if user_txt:
    pred = model.predict([user_txt])[0]
    probs = model.predict_proba([user_txt])[0]
    proba_df = pd.DataFrame({"Class": model.classes_, "Probability": np.round(probs,3)})
    st.success(f"Prediction: {pred}")
    figp = px.bar(proba_df.sort_values("Probability", ascending=False),
                  x="Class", y="Probability", color="Class", color_discrete_sequence=color_seq, height=280)
    st.plotly_chart(figp, use_container_width=True)
else:
    st.info("Type anything above to see model prediction and confidence.")

# ---------- Download CSV ----------
st.subheader("Download")
csv_buffer = StringIO()
filtered.to_csv(csv_buffer, index=False)
st.download_button("Download filtered CSV", csv_buffer.getvalue(), file_name="abuse_filtered.csv", mime="text/csv")

# ---------- End (no footer line) ----------

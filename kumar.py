import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Kumar ML Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Sora', sans-serif;
    }
    .main { background-color: #0a0e1a; }
    .stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1529 50%, #0a0e1a 100%); }

    .hero-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d4ff, #7b2fff, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        text-align: center;
        color: #8892b0;
        font-size: 1rem;
        margin-bottom: 2rem;
        letter-spacing: 0.08em;
    }
    .project-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(0,212,255,0.2);
        border-radius: 16px;
        padding: 1.4rem;
        margin-bottom: 1rem;
        transition: all 0.3s;
    }
    .metric-card {
        background: rgba(0,212,255,0.08);
        border: 1px solid rgba(0,212,255,0.3);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-val {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        color: #00d4ff;
    }
    .metric-label {
        color: #8892b0;
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }
    .tag {
        display: inline-block;
        background: rgba(123,47,255,0.2);
        border: 1px solid rgba(123,47,255,0.4);
        color: #a78bfa;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        margin-right: 4px;
    }
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(0,212,255,0.2);
        border-radius: 10px;
        color: white;
    }
    .stSlider > div > div > div { background: #00d4ff !important; }
    .success-box {
        background: rgba(0,255,136,0.1);
        border: 1px solid rgba(0,255,136,0.3);
        border-radius: 12px;
        padding: 1rem 1.4rem;
        color: #00ff88;
        font-family: 'Space Mono', monospace;
        font-size: 1.1rem;
    }
    div[data-testid="stSidebar"] {
        background: rgba(10,14,26,0.95);
        border-right: 1px solid rgba(0,212,255,0.15);
    }
    h1, h2, h3 { color: #ccd6f6 !important; }
    p, label { color: #8892b0 !important; }
    .stButton > button {
        background: linear-gradient(90deg, #00d4ff, #7b2fff);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 2rem;
        font-family: 'Sora', sans-serif;
        font-weight: 600;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar navigation ────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🤖 Kumar ML Studio")
    st.markdown("---")
    project = st.selectbox("Choose a Project", [
        "🏠  Home Dashboard",
        "🚗  Car Price Predictor",
        "📉  Customer Churn Predictor",
        "🌸  Iris Flower Classifier",
        "💰  Salary Estimator",
        "📊  Data Explorer & EDA",
    ])
    st.markdown("---")
    st.markdown("<span style='color:#8892b0;font-size:0.8rem'>Built with Streamlit + Scikit-learn</span>", unsafe_allow_html=True)
    st.markdown("<span style='color:#8892b0;font-size:0.8rem'>by Vijayakumar Gokul Kumar</span>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# 1. HOME DASHBOARD
# ════════════════════════════════════════════════════════════════
if project == "🏠  Home Dashboard":
    st.markdown('<div class="hero-title">Kumar ML Studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">A collection of Machine Learning & Data Science projects built with Python</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><div class="metric-val">5</div><div class="metric-label">ML Projects</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><div class="metric-val">4</div><div class="metric-label">Algorithms</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div class="metric-val">95%</div><div class="metric-label">Best Accuracy</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card"><div class="metric-val">3</div><div class="metric-label">Dataset Types</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📂 Projects Overview")

    projects_info = [
        ("🚗 Car Price Predictor", "Linear Regression", "Predict resale value based on age, km, fuel type & owner", ["Regression", "Pandas", "Sklearn"]),
        ("📉 Customer Churn Predictor", "Random Forest", "Predict if a telecom customer will churn", ["Classification", "Random Forest", "Confusion Matrix"]),
        ("🌸 Iris Flower Classifier", "Logistic Regression", "Classify iris species from petal/sepal measurements", ["Classification", "Multiclass", "EDA"]),
        ("💰 Salary Estimator", "Linear Regression", "Estimate salary from years of experience", ["Regression", "Visualization", "R² Score"]),
        ("📊 Data Explorer", "EDA", "Upload any CSV and explore it instantly", ["EDA", "Statistics", "Heatmap"]),
    ]

    for name, algo, desc, tags in projects_info:
        tag_html = " ".join([f'<span class="tag">{t}</span>' for t in tags])
        st.markdown(f"""
        <div class="project-card">
            <strong style="color:#ccd6f6;font-size:1.05rem">{name}</strong>
            <span style="float:right;background:rgba(0,212,255,0.1);border:1px solid rgba(0,212,255,0.3);color:#00d4ff;padding:2px 10px;border-radius:20px;font-size:0.75rem">{algo}</span>
            <br><span style="color:#8892b0;font-size:0.88rem">{desc}</span>
            <br><br>{tag_html}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.info("👈 Select a project from the sidebar to get started!")


# ════════════════════════════════════════════════════════════════
# 2. CAR PRICE PREDICTOR
# ════════════════════════════════════════════════════════════════
elif project == "🚗  Car Price Predictor":
    st.title("🚗 Car Resale Price Predictor")
    st.caption("Linear Regression model trained on synthetic car dataset")

    # Generate synthetic training data
    np.random.seed(42)
    n = 500
    years = np.random.randint(2000, 2024, n)
    km = np.random.randint(5000, 250000, n)
    fuel = np.random.choice([0, 1, 2], n)        # 0=Petrol, 1=Diesel, 2=Electric
    owner = np.random.choice([0, 1, 2], n)       # 0=First, 1=Second, 2=Third
    age = 2024 - years
    price = (800000 - age * 38000 - km * 0.4
             + fuel * 60000 - owner * 70000
             + np.random.normal(0, 30000, n))
    price = np.clip(price, 50000, 1500000)

    df = pd.DataFrame({"age": age, "km": km, "fuel": fuel, "owner": owner, "price": price})
    X = df[["age", "km", "fuel", "owner"]]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Enter Car Details")
        year = st.slider("Year of Manufacture", 2000, 2024, 2018)
        km_driven = st.number_input("Kilometres Driven", 0, 300000, 50000, step=5000)
        fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Electric"])
        owner_type = st.selectbox("Owner", ["First Owner", "Second Owner", "Third Owner"])

        fuel_map = {"Petrol": 0, "Diesel": 1, "Electric": 2}
        owner_map = {"First Owner": 0, "Second Owner": 1, "Third Owner": 2}

        if st.button("🔮 Predict Price"):
            inp = [[2024 - year, km_driven, fuel_map[fuel_type], owner_map[owner_type]]]
            predicted = model.predict(inp)[0]
            predicted = max(predicted, 50000)
            st.markdown(f'<div class="success-box">Estimated Price: ₹ {predicted:,.0f}</div>', unsafe_allow_html=True)

            st.markdown("#### Price Breakdown")
            factors = {
                "Base value": 800000,
                "Age depreciation": -(2024 - year) * 38000,
                "KM depreciation": -km_driven * 0.4,
                "Fuel bonus": fuel_map[fuel_type] * 60000,
                "Owner penalty": -owner_map[owner_type] * 70000,
            }
            for k, v in factors.items():
                color = "#00ff88" if v >= 0 else "#ff6b6b"
                st.markdown(f"<span style='color:{color}'>{'+' if v>=0 else ''}{v:,.0f}</span> &nbsp; {k}", unsafe_allow_html=True)

    with col2:
        st.subheader("Model Performance")
        c1, c2 = st.columns(2)
        c1.metric("R² Score", f"{r2:.3f}")
        c2.metric("RMSE", f"₹{rmse:,.0f}")

        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0d1529')
        ax.set_facecolor('#0a0e1a')
        ax.scatter(y_test / 1e5, y_pred / 1e5, alpha=0.4, color='#00d4ff', s=15)
        mn = min(y_test.min(), y_pred.min()) / 1e5
        mx = max(y_test.max(), y_pred.max()) / 1e5
        ax.plot([mn, mx], [mn, mx], 'r--', lw=1.5, label='Perfect fit')
        ax.set_xlabel("Actual (₹ Lakhs)", color='#8892b0')
        ax.set_ylabel("Predicted (₹ Lakhs)", color='#8892b0')
        ax.set_title("Actual vs Predicted", color='#ccd6f6')
        ax.tick_params(colors='#8892b0')
        ax.legend(labelcolor='#8892b0', facecolor='#0d1529')
        for spine in ax.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig)
        plt.close()

        st.subheader("Price vs Age")
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        fig2.patch.set_facecolor('#0d1529')
        ax2.set_facecolor('#0a0e1a')
        ages = np.arange(1, 25)
        prices_petrol = [model.predict([[a, 50000, 0, 0]])[0] / 1e5 for a in ages]
        prices_diesel = [model.predict([[a, 50000, 1, 0]])[0] / 1e5 for a in ages]
        ax2.plot(ages, prices_petrol, color='#00d4ff', label='Petrol', lw=2)
        ax2.plot(ages, prices_diesel, color='#7b2fff', label='Diesel', lw=2)
        ax2.set_xlabel("Car Age (years)", color='#8892b0')
        ax2.set_ylabel("Price (₹ Lakhs)", color='#8892b0')
        ax2.tick_params(colors='#8892b0')
        ax2.legend(labelcolor='#8892b0', facecolor='#0d1529')
        for spine in ax2.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig2)
        plt.close()


# ════════════════════════════════════════════════════════════════
# 3. CUSTOMER CHURN PREDICTOR
# ════════════════════════════════════════════════════════════════
elif project == "📉  Customer Churn Predictor":
    st.title("📉 Customer Churn Predictor")
    st.caption("Random Forest Classifier trained on telecom customer data")

    np.random.seed(99)
    n = 800
    tenure     = np.random.randint(1, 72, n)
    monthly    = np.random.uniform(20, 120, n)
    support    = np.random.randint(0, 10, n)
    contract   = np.random.choice([0, 1, 2], n)   # 0=Month,1=1yr,2=2yr
    churn_prob = (0.6 - tenure * 0.006 + monthly * 0.003
                  + support * 0.04 - contract * 0.15
                  + np.random.normal(0, 0.1, n))
    churn = (churn_prob > 0.4).astype(int)

    df = pd.DataFrame({"tenure": tenure, "monthly_charges": monthly,
                       "support_calls": support, "contract": contract, "churn": churn})
    X = df.drop("churn", axis=1)
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Customer Details")
        tenure_val   = st.slider("Tenure (months)", 1, 72, 24)
        monthly_val  = st.slider("Monthly Charges (₹)", 20, 120, 65)
        support_val  = st.slider("Support Calls (last year)", 0, 10, 2)
        contract_val = st.selectbox("Contract Type", ["Month-to-Month", "1 Year", "2 Year"])
        contract_map = {"Month-to-Month": 0, "1 Year": 1, "2 Year": 2}

        if st.button("🔮 Predict Churn"):
            inp = [[tenure_val, monthly_val, support_val, contract_map[contract_val]]]
            pred = clf.predict(inp)[0]
            prob = clf.predict_proba(inp)[0][1]
            if pred == 1:
                st.error(f"⚠️ HIGH CHURN RISK — {prob*100:.1f}% probability")
                st.markdown("**Recommendations:**")
                st.write("• Offer a loyalty discount")
                st.write("• Upgrade to annual contract")
                st.write("• Assign dedicated support agent")
            else:
                st.success(f"✅ LOW CHURN RISK — {prob*100:.1f}% churn probability")
                st.write("Customer is likely to stay. Keep up the service quality!")

        st.subheader("Feature Importance")
        fi = pd.DataFrame({
            "Feature": ["Tenure", "Monthly Charges", "Support Calls", "Contract"],
            "Importance": clf.feature_importances_
        }).sort_values("Importance", ascending=True)
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor('#0d1529')
        ax.set_facecolor('#0a0e1a')
        colors = ['#7b2fff', '#00d4ff', '#ff6b6b', '#00ff88']
        ax.barh(fi["Feature"], fi["Importance"], color=colors)
        ax.set_xlabel("Importance", color='#8892b0')
        ax.tick_params(colors='#8892b0')
        for spine in ax.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Model Performance")
        st.metric("Accuracy", f"{acc*100:.1f}%")

        fig2, ax2 = plt.subplots(figsize=(4, 3.5))
        fig2.patch.set_facecolor('#0d1529')
        ax2.set_facecolor('#0a0e1a')
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=["Stay", "Churn"],
                    yticklabels=["Stay", "Churn"], ax=ax2)
        ax2.set_title("Confusion Matrix", color='#ccd6f6')
        ax2.tick_params(colors='#8892b0')
        st.pyplot(fig2)
        plt.close()

        st.subheader("Churn by Tenure")
        fig3, ax3 = plt.subplots(figsize=(5, 3))
        fig3.patch.set_facecolor('#0d1529')
        ax3.set_facecolor('#0a0e1a')
        churned     = df[df["churn"] == 1]["tenure"]
        not_churned = df[df["churn"] == 0]["tenure"]
        ax3.hist(not_churned, bins=20, alpha=0.7, color='#00d4ff', label='Stayed')
        ax3.hist(churned,     bins=20, alpha=0.7, color='#ff6b6b', label='Churned')
        ax3.set_xlabel("Tenure (months)", color='#8892b0')
        ax3.set_ylabel("Count", color='#8892b0')
        ax3.legend(labelcolor='#8892b0', facecolor='#0d1529')
        ax3.tick_params(colors='#8892b0')
        for spine in ax3.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig3)
        plt.close()


# ════════════════════════════════════════════════════════════════
# 4. IRIS CLASSIFIER
# ════════════════════════════════════════════════════════════════
elif project == "🌸  Iris Flower Classifier":
    st.title("🌸 Iris Flower Classifier")
    st.caption("Logistic Regression multiclass classifier on the classic Iris dataset")

    from sklearn.datasets import load_iris
    iris = load_iris()
    X    = iris.data
    y    = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    df_iris = pd.DataFrame(X, columns=iris.feature_names)
    df_iris["species"] = [iris.target_names[i] for i in y]

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Flower Measurements")
        sl = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
        sw = st.slider("Sepal Width  (cm)", 2.0, 4.5, 3.0, 0.1)
        pl = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0, 0.1)
        pw = st.slider("Petal Width  (cm)", 0.1, 2.5, 1.2, 0.1)

        if st.button("🌸 Classify Flower"):
            pred  = model.predict([[sl, sw, pl, pw]])[0]
            proba = model.predict_proba([[sl, sw, pl, pw]])[0]
            species = iris.target_names[pred]
            emoji = {"setosa": "🌷", "versicolor": "🌼", "virginica": "🌺"}
            st.markdown(f'<div class="success-box">{emoji[species]} Predicted: {species.upper()}</div>', unsafe_allow_html=True)
            st.markdown("#### Confidence Scores")
            for i, name in enumerate(iris.target_names):
                st.progress(float(proba[i]), text=f"{name}: {proba[i]*100:.1f}%")

    with col2:
        st.metric("Model Accuracy", f"{acc*100:.1f}%")

        st.subheader("Sepal: Length vs Width")
        colors_map = {"setosa": "#00d4ff", "versicolor": "#7b2fff", "virginica": "#ff6b6b"}
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0d1529')
        ax.set_facecolor('#0a0e1a')
        for sp in df_iris["species"].unique():
            sub = df_iris[df_iris["species"] == sp]
            ax.scatter(sub["sepal length (cm)"], sub["sepal width (cm)"],
                       label=sp, color=colors_map[sp], alpha=0.7, s=30)
        ax.set_xlabel("Sepal Length", color='#8892b0')
        ax.set_ylabel("Sepal Width", color='#8892b0')
        ax.tick_params(colors='#8892b0')
        ax.legend(labelcolor='#8892b0', facecolor='#0d1529')
        for spine in ax.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig)
        plt.close()

        st.subheader("Petal: Length vs Width")
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig2.patch.set_facecolor('#0d1529')
        ax2.set_facecolor('#0a0e1a')
        for sp in df_iris["species"].unique():
            sub = df_iris[df_iris["species"] == sp]
            ax2.scatter(sub["petal length (cm)"], sub["petal width (cm)"],
                        label=sp, color=colors_map[sp], alpha=0.7, s=30)
        ax2.set_xlabel("Petal Length", color='#8892b0')
        ax2.set_ylabel("Petal Width", color='#8892b0')
        ax2.tick_params(colors='#8892b0')
        ax2.legend(labelcolor='#8892b0', facecolor='#0d1529')
        for spine in ax2.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig2)
        plt.close()


# ════════════════════════════════════════════════════════════════
# 5. SALARY ESTIMATOR
# ════════════════════════════════════════════════════════════════
elif project == "💰  Salary Estimator":
    st.title("💰 Salary Estimator")
    st.caption("Linear Regression based on years of experience, role & skills")

    np.random.seed(7)
    n = 400
    exp       = np.random.uniform(0, 20, n)
    role      = np.random.choice([0, 1, 2, 3], n)    # 0=Data Analyst,1=Data Scientist,2=ML Eng,3=Data Eng
    skills    = np.random.randint(1, 10, n)
    salary    = (300000 + exp * 60000 + role * 120000
                 + skills * 20000 + np.random.normal(0, 40000, n))
    salary    = np.clip(salary, 250000, 2500000)

    df = pd.DataFrame({"experience": exp, "role": role, "skills": skills, "salary": salary})
    X  = df[["experience", "role", "skills"]]
    y  = df["salary"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    r2   = r2_score(y_test, model.predict(X_test))

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Your Profile")
        exp_val   = st.slider("Years of Experience", 0, 20, 3)
        role_name = st.selectbox("Job Role", ["Data Analyst", "Data Scientist", "ML Engineer", "Data Engineer"])
        role_map  = {"Data Analyst": 0, "Data Scientist": 1, "ML Engineer": 2, "Data Engineer": 3}
        skills_val = st.slider("Skills Score (1–10)", 1, 10, 5)

        if st.button("💰 Estimate Salary"):
            inp = [[exp_val, role_map[role_name], skills_val]]
            sal = model.predict(inp)[0]
            sal = max(sal, 250000)
            st.markdown(f'<div class="success-box">₹ {sal:,.0f} / year<br><span style="font-size:0.8rem;color:#00d4ff">≈ ₹ {sal/12:,.0f} / month</span></div>', unsafe_allow_html=True)

            st.markdown("#### Salary Breakdown")
            base_s   = 300000
            exp_add  = exp_val * 60000
            role_add = role_map[role_name] * 120000
            skill_add = skills_val * 20000
            items = [("Base salary", base_s), ("Experience bonus", exp_add),
                     ("Role premium", role_add), ("Skills bonus", skill_add)]
            for label, val in items:
                pct = val / sal * 100
                st.progress(min(pct / 100, 1.0), text=f"{label}: ₹{val:,.0f}")

    with col2:
        st.metric("R² Score", f"{r2:.3f}")
        st.subheader("Salary vs Experience")
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0d1529')
        ax.set_facecolor('#0a0e1a')
        role_colors = ['#00d4ff', '#7b2fff', '#ff6b6b', '#00ff88']
        role_names  = ["Data Analyst", "Data Scientist", "ML Engineer", "Data Engineer"]
        exps = np.linspace(0, 20, 100)
        for r_idx in range(4):
            sals = [model.predict([[e, r_idx, 5]])[0] / 1e5 for e in exps]
            ax.plot(exps, sals, color=role_colors[r_idx], label=role_names[r_idx], lw=2)
        ax.set_xlabel("Experience (years)", color='#8892b0')
        ax.set_ylabel("Salary (₹ Lakhs)", color='#8892b0')
        ax.tick_params(colors='#8892b0')
        ax.legend(labelcolor='#8892b0', facecolor='#0d1529', fontsize=7)
        for spine in ax.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig)
        plt.close()

        st.subheader("Salary Distribution by Role")
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        fig2.patch.set_facecolor('#0d1529')
        ax2.set_facecolor('#0a0e1a')
        for r_idx, (rn, rc) in enumerate(zip(role_names, role_colors)):
            subset = df[df["role"] == r_idx]["salary"] / 1e5
            ax2.hist(subset, bins=15, alpha=0.6, color=rc, label=rn)
        ax2.set_xlabel("Salary (₹ Lakhs)", color='#8892b0')
        ax2.set_ylabel("Count", color='#8892b0')
        ax2.tick_params(colors='#8892b0')
        ax2.legend(labelcolor='#8892b0', facecolor='#0d1529', fontsize=7)
        for spine in ax2.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig2)
        plt.close()


# ════════════════════════════════════════════════════════════════
# 6. DATA EXPLORER & EDA
# ════════════════════════════════════════════════════════════════
elif project == "📊  Data Explorer & EDA":
    st.title("📊 Data Explorer & EDA")
    st.caption("Upload any CSV file and explore it instantly with statistics & visualizations")

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
    else:
        st.info("No file uploaded — showing a sample dataset (Car Price Data)")
        np.random.seed(42)
        n = 200
        df = pd.DataFrame({
            "year":          np.random.randint(2005, 2024, n),
            "km_driven":     np.random.randint(5000, 200000, n),
            "fuel":          np.random.choice(["Petrol", "Diesel", "Electric"], n),
            "owner":         np.random.choice(["First", "Second", "Third"], n),
            "selling_price": np.random.randint(100000, 1500000, n),
        })

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows",    df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing", int(df.isnull().sum().sum()))
    col4.metric("Num cols", len(df.select_dtypes(include=np.number).columns))

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    if len(num_cols) >= 2:
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor('#0d1529')
        ax.set_facecolor('#0a0e1a')
        corr = df[num_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    linewidths=0.5, ax=ax, annot_kws={"size": 9})
        ax.tick_params(colors='#8892b0')
        ax.set_title("Feature Correlation", color='#ccd6f6')
        st.pyplot(fig)
        plt.close()

    if num_cols:
        st.subheader("Distribution Plot")
        selected_col = st.selectbox("Select column", num_cols)
        fig2, ax2 = plt.subplots(figsize=(7, 3))
        fig2.patch.set_facecolor('#0d1529')
        ax2.set_facecolor('#0a0e1a')
        ax2.hist(df[selected_col].dropna(), bins=30, color='#00d4ff', edgecolor='#0a0e1a', alpha=0.8)
        ax2.set_xlabel(selected_col, color='#8892b0')
        ax2.set_ylabel("Frequency", color='#8892b0')
        ax2.tick_params(colors='#8892b0')
        for spine in ax2.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig2)
        plt.close()

    if cat_cols:
        st.subheader("Category Counts")
        selected_cat = st.selectbox("Select category column", cat_cols)
        counts = df[selected_cat].value_counts()
        fig3, ax3 = plt.subplots(figsize=(6, 3))
        fig3.patch.set_facecolor('#0d1529')
        ax3.set_facecolor('#0a0e1a')
        bars = ax3.bar(counts.index, counts.values,
                       color=['#00d4ff', '#7b2fff', '#ff6b6b', '#00ff88'][:len(counts)])
        ax3.set_xlabel(selected_cat, color='#8892b0')
        ax3.set_ylabel("Count", color='#8892b0')
        ax3.tick_params(colors='#8892b0')
        for spine in ax3.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig3)
        plt.close()

    if len(num_cols) >= 2:
        st.subheader("Scatter Plot")
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X axis", num_cols, index=0)
        y_col = c2.selectbox("Y axis", num_cols, index=min(1, len(num_cols)-1))
        fig4, ax4 = plt.subplots(figsize=(7, 4))
        fig4.patch.set_facecolor('#0d1529')
        ax4.set_facecolor('#0a0e1a')
        ax4.scatter(df[x_col], df[y_col], color='#00d4ff', alpha=0.5, s=20)
        ax4.set_xlabel(x_col, color='#8892b0')
        ax4.set_ylabel(y_col, color='#8892b0')
        ax4.tick_params(colors='#8892b0')
        for spine in ax4.spines.values(): spine.set_edgecolor('#1e2d4a')
        st.pyplot(fig4)
        plt.close()
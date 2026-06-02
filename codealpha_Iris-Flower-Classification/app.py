import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Cyberpunk Iris AI Lab",
    page_icon="🌌",
    layout="wide"
)

st.markdown("""
<style>

body{
background-color:#050816;
color:white;
}

.main{
background:linear-gradient(135deg,#050816,#0a0f2c);
}

.glow{
padding:18px;
border-radius:18px;
background:rgba(20,20,40,0.85);
box-shadow:0 0 30px cyan;
margin-bottom:20px;
}

.bigtitle{
font-size:52px;
font-weight:900;
color:#00F5FF;
text-align:center;
text-shadow:0 0 25px #00F5FF;
}

.subtitle{
font-size:22px;
text-align:center;
color:#BB86FC;
}

.metric-card{
background:#111633;
padding:20px;
border-radius:18px;
box-shadow:0 0 18px #00F5FF;
}

</style>
""",unsafe_allow_html=True)

st.markdown(
"""
<div class='bigtitle'>
⚡ CYBERPUNK IRIS AI LAB ⚡
</div>

<div class='subtitle'>
Advanced Machine Learning Dashboard
<br>
Developed by <b>Sudeeksha K</b>
</div>
""",
unsafe_allow_html=True
)

iris=load_iris()

df=pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"]=iris.target_names[iris.target]

X=iris.data
y=iris.target

X_train,X_test,y_train,y_test=train_test_split(
X,
y,
test_size=0.2,
random_state=42,
stratify=y
)

scaler=StandardScaler()

X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

models={

"KNN":KNeighborsClassifier(n_neighbors=3),

"Random Forest":RandomForestClassifier(),

"SVM":SVC(probability=True),

"Logistic Regression":LogisticRegression()

}

scores={}

for name,model in models.items():

    model.fit(X_train_scaled,y_train)

    pred=model.predict(X_test_scaled)

    scores[name]=accuracy_score(y_test,pred)

best_model_name=max(scores,key=scores.get)

best_model=models[best_model_name]

st.sidebar.title("⚡ Navigation")

page=st.sidebar.radio(

"Choose",

[
"🏠 Home",
"🌸 Predict Flower",
"📊 Analytics",
"🤖 Model Arena",
"📂 Dataset Explorer"
]

)

if page=="🏠 Home":

    col1,col2,col3=st.columns(3)

    with col1:
        st.metric(
            "Best Model",
            best_model_name
        )

    with col2:
        st.metric(
            "Accuracy",
            f"{scores[best_model_name]*100:.2f}%"
        )

    with col3:
        st.metric(
            "Dataset Size",
            len(df)
        )

    st.markdown("---")

    fig=px.scatter_3d(
        df,
        x='sepal length (cm)',
        y='sepal width (cm)',
        z='petal length (cm)',
        color='species'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

if page=="🌸 Predict Flower":

    st.header("🌸 Live Flower Prediction")

    c1,c2=st.columns(2)

    with c1:

        sl=st.slider(
            "Sepal Length",
            4.0,
            8.0,
            5.1
        )

        sw=st.slider(
            "Sepal Width",
            2.0,
            5.0,
            3.5
        )

    with c2:

        pl=st.slider(
            "Petal Length",
            1.0,
            7.0,
            1.4
        )

        pw=st.slider(
            "Petal Width",
            0.1,
            3.0,
            0.2
        )

    if st.button("⚡ Predict"):

        sample=np.array(
            [[sl,sw,pl,pw]]
        )

        scaled=scaler.transform(sample)

        prediction=best_model.predict(
            scaled
        )[0]

        probs=best_model.predict_proba(
            scaled
        )[0]

        flower=iris.target_names[
            prediction
        ]

        st.success(
            f"Predicted Flower: {flower.upper()} 🌺"
        )

        conf=np.max(probs)*100

        st.info(
            f"Confidence: {conf:.2f}%"
        )
        prob_df = pd.DataFrame({
            "Species": iris.target_names,
            "Probability": probs
        })

        fig = px.bar(
            prob_df,
            x="Species",
            y="Probability",
            color="Species",
            title="Prediction Confidence"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("### 🧠 AI Explanation Engine")

        if pl>4.5:
            st.write(
                "Large petal length strongly indicates Virginica."
            )

        elif pl>2.5:
            st.write(
                "Medium petal dimensions suggest Versicolor."
            )

        else:
            st.write(
                "Short petal dimensions match Setosa."
            )

if page=="📊 Analytics":

    st.header(
        "📊 Cyber Analytics Dashboard"
    )

    fig1=px.scatter(
        df,
        x='sepal length (cm)',
        y='petal length (cm)',
        color='species',
        size='petal width (cm)'
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    corr=df.drop(
        columns=['species']
    ).corr()

    heat=px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale='Turbo'
    )

    st.plotly_chart(
        heat,
        use_container_width=True
    )

    box=px.box(
        df,
        x='species',
        y='petal length (cm)',
        color='species'
    )

    st.plotly_chart(
        box,
        use_container_width=True
    )

    hist=px.histogram(
        df,
        x='sepal width (cm)',
        color='species',
        marginal='violin'
    )

    st.plotly_chart(
        hist,
        use_container_width=True
    )

if page=="🤖 Model Arena":

    st.header(
        "🤖 Machine Learning Battle Arena"
    )

    leaderboard=pd.DataFrame({

        "Model":list(
            scores.keys()
        ),

        "Accuracy":[
            round(v*100,2)
            for v in scores.values()
        ]

    })

    st.dataframe(
        leaderboard,
        use_container_width=True
    )

    arena=px.bar(

        leaderboard,

        x='Model',
        y='Accuracy',

        color='Accuracy',

        color_continuous_scale='plasma'

    )

    st.plotly_chart(
        arena,
        use_container_width=True
    )

    st.success(
        f"🏆 Winner: {best_model_name}"
    )

if page=="📂 Dataset Explorer":

    st.header(
        "📂 Dataset Explorer"
    )

    species_filter=st.multiselect(

        "Filter Species",

        df["species"].unique(),

        default=df["species"].unique()

    )

    filtered=df[
        df["species"].isin(
            species_filter
        )
    ]

    st.dataframe(
        filtered,
        use_container_width=True
    )

    csv=filtered.to_csv(
        index=False
    )

    st.download_button(

        "⬇ Download CSV",

        csv,

        "iris_filtered.csv",

        "text/csv"

    )

    pie=px.pie(

        filtered,

        names='species',

        title='Species Distribution'

    )

    st.plotly_chart(
        pie,
        use_container_width=True
    )

st.markdown("---")

st.markdown("""

<div style='text-align:center;
color:#00F5FF;
font-size:18px;
padding:15px;'>

⚡  Iris Classification 
            AI Lab • Developed by Sudeeksha Kandhi ⚡

</div>

""",unsafe_allow_html=True)
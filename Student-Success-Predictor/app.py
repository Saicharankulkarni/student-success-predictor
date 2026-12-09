
import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Student Success Predictor",
    page_icon="🎓",
    layout="wide"
)
# ---------------- PROFESSIONAL DARK THEME ----------------


st.markdown("""
<style>

[data-testid="stPlotlyChart"] {
    background-color: #111827;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 12px;
}

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

h1, h2, h3 {
    color: #F8FAFC;
    font-weight: 700;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stForm"] {
    background-color: #111827;
    padding: 24px;
    border: 1px solid #263449;
    border-radius: 16px;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #2563EB, #7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    border: 1px solid #60A5FA;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "student_success_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
# Initialize prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("🎓 Student Success")
st.sidebar.caption("AI-Powered Academic Insights")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Predict Student",
        "Analytics",
        "Prediction History",
        "About Model"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Powered by Machine Learning")
st.sidebar.caption("Random Forest Classifier")
# ---------------- DASHBOARD PAGE ----------------


if page == "Dashboard":

    st.title("🎓 Student Success Predictor")
    st.caption("AI-powered academic performance intelligence")

    st.divider()

    st.markdown("""
<div style="
    background: linear-gradient(135deg, #172554, #312E81);
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #3730A3;
">
    <h2 style="color: white; margin-bottom: 10px;">
        Welcome to Student Success Predictor 👋
    </h2>
    <p style="color: #DBEAFE; font-size: 16px;">
        An intelligent machine learning platform that analyzes
        student data, predicts academic outcomes, and identifies
        students who may need additional academic support.
    </p>
    <p style="color: #BFDBFE; font-size: 13px;">
        DATA-DRIVEN INSIGHTS • MACHINE LEARNING • STUDENT SUCCESS
    </p>
</div>
""", unsafe_allow_html=True)

    # Load dataset for dashboard statistics
    DASHBOARD_DATA_PATH = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "raw",
        "student-mat.csv"
    )

    if os.path.exists(DASHBOARD_DATA_PATH):

        dashboard_df = pd.read_csv(
            DASHBOARD_DATA_PATH,
            sep=";"
        )

        total_students = len(dashboard_df)

        passed_students = (
            dashboard_df["G3"] >= 10
        ).sum()

        failed_students = (
            dashboard_df["G3"] < 10
        ).sum()

        pass_rate = (
            passed_students / total_students
        ) * 100

        st.markdown("""
<h3 style="color:#60A5FA; margin-top:20px;">
    📈 Dataset Overview
</h3>
<p style="color:#94A3B8; font-size:14px;">
    A quick snapshot of student academic performance.
</p>
""", unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
    "👨‍🎓 Total Students",
    total_students,
    help="Total number of students in the dataset"
)

        col2.metric(
    "✅ Passed Students",
    int(passed_students),
    help="Students who scored 10 or above"
)
        col3.metric(
    "❌ Failed Students",
    int(failed_students),
    help="Students who scored below 10"
)

        col4.metric(
    "📈 Overall Pass Rate",
    f"{pass_rate:.1f}%",
    help="Percentage of students who passed"
)
        st.divider()

        st.subheader("📊 Student Performance Distribution")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Successful Students",
                f"{pass_rate:.1f}%"
            )
            st.progress(pass_rate / 100)

        with col2:
            fail_rate = 100 - pass_rate

            st.metric(
                "Students Needing Attention",
                f"{fail_rate:.1f}%"
            )
            st.progress(fail_rate / 100)

        # Pass vs Fail Donut Chart
        import plotly.express as px

        st.subheader("🎯 Pass vs Fail Distribution")

        result_data = pd.DataFrame({
            "Result": ["Pass", "Fail"],
            "Students": [passed_students, failed_students]
        })

        fig = px.pie(
    result_data,
    names="Result",
    values="Students",
    hole=0.65,
    title="Student Result Distribution",
    color="Result",
    color_discrete_map={
        "Pass": "#22C55E",
        "Fail": "#EF4444"
    }
)

        fig.update_traces(
            textinfo="label+percent",
            textposition="inside"
        )

        fig.update_layout(
    paper_bgcolor="#0B1120",
    plot_bgcolor="#0B1120",
    font_color="#F8FAFC",
    title_font_color="#F8FAFC",
    title_x=0.5,
    legend_title_text="Student Result",
    margin=dict(t=70, b=30, l=30, r=30)
)
    

        st.plotly_chart(
            fig,
            use_container_width=True
        )

 
        # Feature Importance Analysis
        st.divider()

        st.subheader("🌳 Top 10 Important Student Factors")

        feature_names = model[:-1].get_feature_names_out()
        importance_values = model[-1].feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=True
        ).tail(10)

        fig_importance = px.bar(
    importance_df,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 10 Features Influencing Predictions",
    color="Importance",
    color_continuous_scale="Blues"
)

        fig_importance.update_layout(
    paper_bgcolor="#0B1120",
    plot_bgcolor="#0B1120",
    font_color="#F8FAFC",
    title_font_color="#F8FAFC",
    title_x=0.5,
    xaxis_title="Importance Score",
    yaxis_title="Student Factors",
    coloraxis_showscale=False,
    margin=dict(t=70, b=40, l=20, r=20)
)

        st.plotly_chart(
            fig_importance,
            use_container_width=True
        )


    st.divider()

    st.markdown("""
<h3 style="color:#A78BFA; margin-top:20px;">
    🤖 Machine Learning Model
</h3>
<p style="color:#94A3B8; font-size:14px;">
    Technical overview of the model powering student predictions.
</p>
""", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "Random Forest")
    col2.metric("Prediction Type", "Pass / Fail")
    col3.metric("Output", "Probability")

    st.divider()

    st.markdown("""
<h3 style="color:#38BDF8; margin-top:20px;">
    🚀 Explore the Platform
</h3>
<p style="color:#94A3B8; font-size:14px;">
    Discover the tools available in your student intelligence platform.
</p>
""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "**🔮 Student Prediction**\n\n"
            "Enter student details and predict their "
            "academic outcome using our trained ML model."
        )

    with col2:
        st.info(
            "**📊 Student Analytics**\n\n"
            "Explore academic patterns, student performance, "
            "and interactive visualizations."
        )

    st.caption(
        "Student Success Predictor | Built with Python, "
        "Scikit-learn and Streamlit"
    )

    st.stop()


elif page == "Analytics":

    import plotly.express as px

    st.title("📊 Student Analytics")
    st.caption("Explore real academic performance patterns")

    DATA_PATH = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "raw",
        "student-mat.csv"
    )

    if not os.path.exists(DATA_PATH):
        st.error("Dataset not found. Please check the data folder.")
        st.stop()

    analytics_df = pd.read_csv(DATA_PATH, sep=";")

    analytics_df["Result"] = analytics_df["G3"].apply(
        lambda grade: "Pass" if grade >= 10 else "Fail"
    )

    # ---------------- INTERACTIVE FILTERS ----------------

    st.subheader("🎯 Filter Student Data")

    filter1, filter2, filter3 = st.columns(3)

    with filter1:
        selected_studytime = st.selectbox(
            "Study Time",
            ["All"] + sorted(analytics_df["studytime"].unique().tolist())
        )

    with filter2:
        selected_failures = st.selectbox(
            "Past Failures",
            ["All"] + sorted(analytics_df["failures"].unique().tolist())
        )

    with filter3:
        selected_result = st.selectbox(
            "Student Result",
            ["All", "Pass", "Fail"]
        )

    filtered_df = analytics_df.copy()

    if selected_studytime != "All":
        filtered_df = filtered_df[
            filtered_df["studytime"] == selected_studytime
        ]

    if selected_failures != "All":
        filtered_df = filtered_df[
            filtered_df["failures"] == selected_failures
        ]

    if selected_result != "All":
        filtered_df = filtered_df[
            filtered_df["Result"] == selected_result
        ]

    st.divider()

    if filtered_df.empty:
        st.warning("No students found for the selected filters.")
        st.stop()

    # ---------------- PERFORMANCE METRICS ----------------

    total_students = len(filtered_df)

    pass_count = (filtered_df["Result"] == "Pass").sum()
    fail_count = (filtered_df["Result"] == "Fail").sum()

    pass_rate = (pass_count / total_students) * 100
    fail_rate = (fail_count / total_students) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", total_students)
    col2.metric("Pass Rate", f"{pass_rate:.1f}%")
    col3.metric("Fail Rate", f"{fail_rate:.1f}%")

    st.divider()

    # ---------------- CHARTS ----------------

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Pass vs Fail Distribution")

        result_counts = filtered_df["Result"].value_counts().reset_index()
        result_counts.columns = ["Result", "Students"]

        fig = px.pie(
            result_counts,
            names="Result",
            values="Students",
            hole=0.55,
            color="Result",
            color_discrete_map={
                "Pass": "#10B981",
                "Fail": "#EF4444"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            font_color="#F8FAFC",
            title_font_size=18
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Average Grade by Study Time")

        study_data = filtered_df.groupby(
            "studytime", as_index=False
        )["G3"].mean()

        fig = px.bar(
            study_data,
            x="studytime",
            y="G3",
            labels={
                "studytime": "Study Time Level",
                "G3": "Average Final Grade"
            },
            color_discrete_sequence=["#6366F1"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            font_color="#F8FAFC",
            title_font_size=18
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ---------------- STUDENT DATA TABLE ----------------

    st.subheader("📋 Academic Performance Overview")

    st.dataframe(
        filtered_df[
            ["studytime", "failures", "absences", "G3", "Result"]
        ].head(10),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing {min(total_students, 10)} of {total_students} filtered students."
    )

    st.stop()




elif page == "Prediction History":

    st.title("📜 Prediction History")
    st.caption("Track previously predicted student results.")

    history = st.session_state.get("prediction_history", [])

    if history:

        history_df = pd.DataFrame(history)

        total = len(history_df)
        passed = (history_df["Result"] == "PASS").sum()
        failed = (history_df["Result"] == "FAIL").sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", total)
        col2.metric("Predicted Pass", passed)
        col3.metric("Predicted Fail", failed)

        st.divider()
        st.subheader("All Predictions")

        # Search and filter predictions
        col1, col2 = st.columns(2)

        with col1:
            search_id = st.text_input("🔍 Search by Prediction ID")

        with col2:
            result_filter = st.selectbox(
                "Filter by Result",
                ["All", "PASS", "FAIL"]
            )

        filtered_history = history_df.copy()

        if search_id.strip():
            filtered_history = filtered_history[
                filtered_history["Prediction ID"].astype(str).str.contains(
                    search_id.strip(), case=False
                )
            ]

        if result_filter != "All":
            filtered_history = filtered_history[
                filtered_history["Result"] == result_filter
            ]

        st.dataframe(
            filtered_history,
            use_container_width=True,
            hide_index=True
        )

        st.caption(f"Showing {len(filtered_history)} predictions.")

        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.rerun()

    else:
        st.info(
            "No predictions yet. Go to Predict Student "
            "and make your first prediction!"
        )

    st.stop()


elif page == "About Model":

    st.title("🤖 About the Machine Learning Model")
    st.caption("Understanding the intelligence behind Student Success Predictor")

    st.divider()

    st.subheader("Model Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "Random Forest")
    col2.metric("Input Features", len(model.feature_names_in_))
    col3.metric("Prediction Classes", "2")

    st.divider()

    st.subheader("🌳 Random Forest Classifier")

    st.write(
        "Random Forest is a supervised machine learning algorithm "
        "that combines multiple decision trees to make predictions. "
        "Each tree produces a prediction, and the final result is "
        "decided through majority voting."
    )

    st.info(
        "Our model predicts whether a student is likely to PASS or FAIL "
        "based on academic, family, social and lifestyle information."
    )

    st.divider()

    st.subheader("📚 Dataset Information")

    DATA_PATH = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "raw",
        "student-mat.csv"
    )

    if os.path.exists(DATA_PATH):

        dataset = pd.read_csv(DATA_PATH, sep=";")

        col1, col2, col3 = st.columns(3)

        col1.metric("Student Records", len(dataset))
        col2.metric("Model Input Features", len(model.feature_names_in_))
        col3.metric("Target Classes", "Pass / Fail")

    st.write(
        "The target variable is created using the final grade (G3). "
        "A grade of 10 or above is classified as Pass, while a grade "
        "below 10 is classified as Fail."
    )

    st.divider()

    st.subheader("⚙️ How the Prediction Works")

    st.write("""
    1. Collect student information through the input form.
    2. Convert the information into the model's expected feature format.
    3. Pass the student data to the trained Random Forest model.
    4. Generate a Pass or Fail prediction.
    5. Calculate the probability of each outcome.
    """)

    st.divider()

    st.subheader("🛠️ Technologies Used")

    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - Random Forest Classifier
    - Streamlit
    - Plotly
    - Joblib
    """)

    st.caption(
        "Student Success Predictor | Machine Learning Project"
    )

    st.stop()


# ---------------- HEADER ----------------
st.title("🎓 Student Success Predictor")
st.subheader("AI-Powered Student Performance Prediction")

st.write(
    "Enter student information below to generate "
    "a machine learning prediction."
)

st.divider()

# ---------------- INPUT FORM ----------------
with st.form("student_prediction_form"):

    st.header("👨‍🎓 Student Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["F", "M"])
        age = st.slider("Age", 15, 22, 17)
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])

    with col2:
        Pstatus = st.selectbox("Parent Status", ["T", "A"])
        Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )
        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

    with col3:
        reason = st.selectbox(
            "Reason for Choosing School",
            ["home", "reputation", "course", "other"]
        )
        guardian = st.selectbox(
            "Guardian",
            ["mother", "father", "other"]
        )
        traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
        studytime = st.selectbox("Study Time", [1, 2, 3, 4])
        failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])

    st.divider()

    st.header("📚 Academic Support & Activities")

    col1, col2, col3 = st.columns(3)

    with col1:
        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Classes", ["yes", "no"])
        activities = st.selectbox("Extra Activities", ["yes", "no"])

    with col2:
        nursery = st.selectbox("Attended Nursery", ["yes", "no"])
        higher = st.selectbox("Higher Education Plans", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])
        romantic = st.selectbox("Romantic Relationship", ["yes", "no"])

    with col3:
        famrel = st.slider("Family Relationship", 1, 5, 4)
        freetime = st.slider("Free Time", 1, 5, 3)
        goout = st.slider("Going Out", 1, 5, 3)
        health = st.slider("Health", 1, 5, 3)

    st.divider()

    st.header("🌟 Lifestyle Information")

    col1, col2 = st.columns(2)

    with col1:
        Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)
        Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)

    with col2:
        absences = st.number_input(
            "Number of School Absences",
            min_value=0,
            max_value=93,
            value=0
        )

    submit = st.form_submit_button(
        "🔮 Predict Student Performance",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------
if submit:

    student_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences
    }

    # Match exact training feature order
    student_df = pd.DataFrame(
        [student_data],
        columns=model.feature_names_in_
    )

    # Generate prediction
    prediction = model.predict(student_df)[0]

    # Map encoded output to actual result
    predicted_class = int(prediction)

    if predicted_class == 1:
        result_label = "PASS"
    else:
        result_label = "FAIL"

    st.divider()
    st.header("📊 Prediction Result")

    if result_label == "PASS":
        st.success("🎉 Student is predicted to PASS!")
    else:
        st.error("⚠️ Student is predicted to FAIL.")

    st.metric(
        label="Predicted Student Result",
        value=result_label
    )

    # Calculate probabilities
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(student_df)[0]

        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        pass_probability = class_probabilities.get(1, 0) * 100
        fail_probability = class_probabilities.get(0, 0) * 100

        # Save prediction to history
        st.session_state.prediction_history.append({
            "Prediction ID": len(st.session_state.prediction_history) + 1,
            "Result": result_label,
            "Pass Probability": round(pass_probability, 2),
            "Fail Probability": round(fail_probability, 2),
            "Date": pd.Timestamp.now().strftime("%d-%m-%Y %H:%M:%S")
})

        # Display probability metrics
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "✅ Pass Probability",
                f"{pass_probability:.2f}%"
            )

        with col2:
            st.metric(
                "❌ Fail Probability",
                f"{fail_probability:.2f}%"
            )

        # Probability chart
        probability_df = pd.DataFrame({
            "Result": ["Pass", "Fail"],
            "Probability (%)": [
                pass_probability,
                fail_probability
            ]
        })

        st.subheader("Prediction Probability Analysis")

        st.bar_chart(
            probability_df.set_index("Result")
        )

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )

        # ---------------- STUDENT RISK INDICATOR ----------------

        st.divider()
        st.subheader("🚦 Student Performance Risk")
        import plotly.graph_objects as go

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fail_probability,
            title={"text": "Fail Probability (%)"},
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#8B5CF6"},
                "steps": [
                    {"range": [0, 30], "color": "#166534"},
                    {"range": [30, 60], "color": "#92400E"},
                    {"range": [60, 100], "color": "#991B1B"}
                ]
            }
        ))

        fig_gauge.update_layout(
            paper_bgcolor="#0B1120",
            font_color="#F8FAFC",
            height=280
        )

        st.plotly_chart(fig_gauge, use_container_width=True)

        if fail_probability < 30:
            risk_level = "LOW RISK"
            st.success(
                f"🟢 {risk_level} — Fail Probability: {fail_probability:.2f}%"
            )

        elif fail_probability < 60:
            risk_level = "MEDIUM RISK"
            st.warning(
                f"🟡 {risk_level} — Fail Probability: {fail_probability:.2f}%"
            )

        else:
            risk_level = "HIGH RISK"
            st.error(
                f"🔴 {risk_level} — Fail Probability: {fail_probability:.2f}%"
            )


        # ---------------- PERSONALIZED STUDENT INSIGHTS ----------------

        st.divider()
        st.subheader("💡 Personalized Student Recommendations")

        recommendations = []

        if studytime <= 2:
            recommendations.append(
                "📚 Try to increase your weekly study time and follow a consistent study schedule."
            )

        if failures > 0:
            recommendations.append(
                "🎯 Focus on subjects where you previously faced difficulties. Consider extra practice."
            )

        if absences > 10:
            recommendations.append(
                "⏰ Improve attendance and avoid unnecessary absences."
            )

        if schoolsup == "no":
            recommendations.append(
                "🏫 Consider asking teachers for additional academic support."
            )

        if famsup == "no":
            recommendations.append(
                "👨‍👩‍👧 Discuss your academic goals with family members and seek encouragement."
            )

        if not recommendations:
            recommendations.append(
                "🌟 Keep maintaining your current study habits and continue working consistently."
            )

        for recommendation in recommendations:
            st.info(recommendation)


    st.caption(
        "Predictions are generated using the trained "
        "Random Forest Machine Learning model."
    )

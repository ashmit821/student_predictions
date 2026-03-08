import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("student_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Student Pass/Fail Predictor", layout="centered")

st.title("🎓 Student Pass / Fail Predictor")

st.write("Enter student details")

st.markdown("---")

attendance_percentage = st.number_input("Attendance Percentage",0,100)
assignments_completed = st.number_input("Assignments Completed",0,20)
class_participation = st.number_input("Class Participation",0,100)
midterm_grade = st.number_input("Midterm Grade",0,100)
projects_submitted = st.number_input("Projects Submitted",0,10)

previous_grades = st.number_input("Previous Grades",0,100)
final_grade = st.number_input("Final Grade",0,100)

student_performance = st.selectbox(
    "Student Performance",
    ["Poor","Average","Good","Excellent"]
)

gender = st.selectbox(
    "Gender",
    ["Male","Female","Other"]
)

# encode performance
performance_map = {
    "Poor":0,
    "Average":1,
    "Good":2,
    "Excellent":3
}

student_performance = performance_map[student_performance]

# gender encoding (same as get_dummies)
gender_Female = 0
gender_Male = 0
gender_Other = 0

if gender == "Male":
    gender_Male = 1
elif gender == "Female":
    gender_Female = 1
else:
    gender_Other = 1


features = np.array([[

    attendance_percentage,
    assignments_completed,
    class_participation,
    midterm_grade,
    projects_submitted,
    student_performance,
    final_grade,
    previous_grades,
    gender_Female,
    gender_Male,
    gender_Other

]])

# scale input
features_scaled = scaler.transform(features)

if st.button("Predict Result"):

    prediction = model.predict(features_scaled)[0]

    if prediction == 1:
        st.success("✅ Student will PASS")
    else:
        st.error("❌ Student will FAIL")
import streamlit as st
import csv
from pathlib import Path
from supabase import create_client

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_PATH = Path(__file__).resolve().parent
DATASET_FILE = BASE_PATH / "dataset" / "student_data.csv"
RESULT_FILE = BASE_PATH / "dataset" / "prediction_results_updated.csv"

st.set_page_config(
    page_title="Academic Performance Prediction System",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# 2. SUPABASE CONNECTION
# ==========================================

@st.cache_resource
def get_supabase():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )

try:
    supabase = get_supabase()
except Exception as error:
    st.error(f"Database connection failed: {error}")
    st.stop()

# ==========================================
# 3. SESSION STATE
# ==========================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_role" not in st.session_state:
    st.session_state.user_role = None

if "user_email" not in st.session_state:
    st.session_state.user_email = None

# ==========================================
# 4. LOGIN
# ==========================================

if not st.session_state.logged_in:

    st.title("🎓 Academic Performance Prediction System")

    st.markdown("### Welcome to the Student Performance Portal")

    st.write("Login using your registered Admin or Faculty account.")

    st.divider()

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:

        st.subheader("🔐 User Login")

        with st.form("login_form"):

            email = st.text_input("Email Address")

            password = st.text_input(
                "Password",
                type="password"
            )

            login_button = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if login_button:

            if not email.strip() or not password:

                st.warning("Enter email and password.")

            else:

                try:

                    response = supabase.auth.sign_in_with_password({
                        "email": email.strip(),
                        "password": password
                    })

                    user_id = response.user.id

                    profile = (
                        supabase.table("profiles")
                        .select("role")
                        .eq("id", user_id)
                        .single()
                        .execute()
                    )

                    role = profile.data["role"].lower()

                    if role not in ["admin", "faculty"]:

                        supabase.auth.sign_out()

                        st.error("Unauthorized account.")
                        st.stop()

                    st.session_state.logged_in = True
                    st.session_state.user_role = role
                    st.session_state.user_email = email.strip()

                    st.success("Login successful!")

                    st.rerun()

                except Exception as error:

                    st.error(f"Login failed: {error}")

    st.stop()

# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.title("🎓 Student Portal")

st.sidebar.success(
    f"Role: {st.session_state.user_role.upper()}"
)

st.sidebar.write(
    f"Email: {st.session_state.user_email}"
)

if st.sidebar.button("Logout"):

    try:
        supabase.auth.sign_out()
    except Exception:
        pass

    st.session_state.logged_in = False
    st.session_state.user_role = None
    st.session_state.user_email = None

    st.rerun()

# ==========================================
# 6. DASHBOARD HEADER
# ==========================================

st.title("📊 Academic Performance Dashboard")

st.write(
    "Predict student final marks using academic performance indicators."
)

st.divider()

# ==========================================
# 7. TRAIN MODEL
# ==========================================

@st.cache_data
def train_model(file_modified):

    with open(
        DATASET_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        students = list(csv.DictReader(file))

    if not students:
        raise ValueError("Dataset is empty.")

    X = []
    Y = []

    for student in students:

        row = [
            float(student["attendance"]),
            float(student["previous_marks"]),
            float(student["cie_marks"]),
            float(student["assignment_marks"])
        ]

        target = float(student["final_marks"])

        X.append(row)
        Y.append(target / 100)

    minimum = [
        min(row[i] for row in X)
        for i in range(4)
    ]

    maximum = [
        max(row[i] for row in X)
        for i in range(4)
    ]

    def normalize(row):

        return [
            (row[i] - minimum[i]) /
            (maximum[i] - minimum[i])
            if maximum[i] != minimum[i] else 0

            for i in range(4)
        ]

    X_scaled = [normalize(row) for row in X]

    weights = [0.0] * 4
    bias = sum(Y) / len(Y)

    learning_rate = 0.1
    epochs = 5000
    n = len(X_scaled)

    for epoch in range(epochs):

        dw = [0.0] * 4
        db = 0.0

        for x, y in zip(X_scaled, Y):

            prediction = sum(
                weights[i] * x[i]
                for i in range(4)
            ) + bias

            error = prediction - y

            for i in range(4):
                dw[i] += error * x[i]

            db += error

        for i in range(4):

            weights[i] -= (
                learning_rate * dw[i] / n
            )

        bias -= learning_rate * db / n

    return weights, bias, minimum, maximum

# ==========================================
# 8. PREDICTION FUNCTION
# ==========================================

def predict_marks(
    attendance,
    previous_marks,
    cie_marks,
    assignment_marks,
    model
):

    weights, bias, minimum, maximum = model

    values = [
        attendance,
        previous_marks,
        cie_marks,
        assignment_marks
    ]

    scaled = [
        (values[i] - minimum[i]) /
        (maximum[i] - minimum[i])
        if maximum[i] != minimum[i] else 0

        for i in range(4)
    ]

    prediction = sum(
        weights[i] * scaled[i]
        for i in range(4)
    ) + bias

    prediction = prediction * 100

    return max(0, min(100, prediction))

# ==========================================
# 9. DATASET CHECK
# ==========================================

if not DATASET_FILE.exists():

    st.error(
        "Training dataset not found. "
        "Please place student_data.csv inside the dataset folder."
    )

    st.stop()

# ==========================================
# 10. MODEL TRAINING
# ==========================================

try:

    model = train_model(
        DATASET_FILE.stat().st_mtime
    )

    st.success("Prediction model is ready.")

except Exception as error:

    st.error(f"Model training failed: {error}")
    st.stop()

# ==========================================
# 11. DASHBOARD METRICS
# ==========================================

try:

    with open(
        DATASET_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        dataset = list(csv.DictReader(file))

    total_students = len(dataset)

    average_marks = (
        sum(float(row["final_marks"]) for row in dataset)
        / total_students
        if total_students > 0 else 0
    )

    average_attendance = (
        sum(float(row["attendance"]) for row in dataset)
        / total_students
        if total_students > 0 else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("📚 Total Students", total_students)

    col2.metric(
        "📊 Average Final Marks",
        f"{average_marks:.2f}"
    )

    col3.metric(
        "📅 Average Attendance",
        f"{average_attendance:.2f}%"
    )

except Exception as error:

    st.warning(f"Dashboard metrics unavailable: {error}")

st.divider()

# ==========================================
# 12. PREDICTION SECTION
# ==========================================

st.header("🔮 Predict Student Performance")

st.write("Enter the student's academic details below.")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        previous_marks = st.number_input(
            "Previous Marks (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

    with col2:

        cie_marks = st.number_input(
            "CIE Marks (out of 50)",
            min_value=0.0,
            max_value=50.0,
            value=25.0
        )

        assignment_marks = st.number_input(
            "Assignment Marks (out of 10)",
            min_value=0.0,
            max_value=10.0,
            value=5.0
        )

    predict_button = st.form_submit_button(
        "🚀 Predict Final Marks",
        use_container_width=True
    )

# ==========================================
# 13. DISPLAY PREDICTION
# ==========================================

if predict_button:

    prediction = predict_marks(
        attendance,
        previous_marks,
        cie_marks,
        assignment_marks,
        model
    )

    st.subheader("Prediction Result")

    st.metric(
        "Predicted Final Marks",
        f"{prediction:.2f} / 100"
    )

    if prediction >= 75:

        st.success("🌟 Excellent Performance")

    elif prediction >= 60:

        st.info("👍 Good Performance")

    elif prediction >= 40:

        st.warning("📚 Average Performance")

    else:

        st.error("⚠️ Student Needs Improvement")

    st.progress(int(prediction))

# ==========================================
# 14. DATASET VIEWER
# ==========================================

st.divider()

st.header("📋 Training Dataset")

if st.checkbox("Show Training Dataset"):

    st.dataframe(
        dataset
        use_container_width=true
    )

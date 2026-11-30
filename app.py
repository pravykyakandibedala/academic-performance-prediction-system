import streamlit as st
import csv
import io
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
# 3. LOGIN SESSION
# ==========================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_role" not in st.session_state:
    st.session_state.user_role = None

if "user_email" not in st.session_state:
    st.session_state.user_email = None

# ==========================================
# 4. LOGIN PAGE
# ==========================================

if not st.session_state.logged_in:

    st.title("🎓 Academic Performance Prediction System")

    st.markdown(
        "### Welcome to the Student Performance Portal"
    )

    st.write(
        "Please log in using your registered "
        "Admin or Faculty account."
    )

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

                st.warning(
                    "Please enter both email and password."
                )

            else:

                try:

                    # Authenticate user
                    response = supabase.auth.sign_in_with_password({
                        "email": email.strip(),
                        "password": password
                    })

                    user_id = response.user.id

                    # Retrieve assigned role
                    profile = (
                        supabase.table("profiles")
                        .select("role")
                        .eq("id", user_id)
                        .single()
                        .execute()
                    )

                    role = profile.data["role"]

                    if role not in ["admin", "faculty"]:

                        supabase.auth.sign_out()

                        st.error(
                            "Unauthorized account."
                        )

                        st.stop()

                    st.session_state.logged_in = True
                    st.session_state.user_role = role
                    st.session_state.user_email = email.strip()

                    st.success("Login successful!")

                    st.rerun()

                # EDITED: Display the actual error
                except Exception as error:

                    st.error(
                        f"Login error: {error}"
                    )

    st.stop()

# ==========================================
# 5. USER INFORMATION AND LOGOUT
# ==========================================

st.sidebar.title("🎓 Student Portal")

st.sidebar.success(
    "Role: " + st.session_state.user_role.upper()
)

st.sidebar.write(
    "Email: " + st.session_state.user_email
)

if st.sidebar.button("Logout"):

    try:
        supabase.auth.sign_out()

    finally:

        st.session_state.logged_in = False
        st.session_state.user_role = None
        st.session_state.user_email = None

        st.rerun()

# ==========================================
# 6. TRAIN LINEAR REGRESSION MODEL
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
        raise ValueError("Training dataset is empty.")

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

        if not (
            0 <= row[0] <= 100
            and 0 <= row[1] <= 100
            and 0 <= row[2] <= 50
            and 0 <= row[3] <= 10
            and 0 <= target <= 100
        ):

            raise ValueError(
                "Invalid marks in training dataset."
            )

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

    X_scaled = [
        normalize(row)
        for row in X
    ]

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
# 7. PREDICT FINAL MARKS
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

    prediction

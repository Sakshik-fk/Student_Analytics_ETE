import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_analysis import add_derived_columns, calculate_analysis_summary

DATA_FILE = Path(__file__).with_name("StudentPerformanceFactors.csv")
DATABASE_FILE = Path(__file__).with_name("student_performance.db")
MISSING_LABEL = "(Missing)"
CSV_COLUMN_TYPES = {
    "Hours_Studied": "INTEGER",
    "Attendance": "INTEGER",
    "Parental_Involvement": "TEXT",
    "Access_to_Resources": "TEXT",
    "Extracurricular_Activities": "TEXT",
    "Sleep_Hours": "INTEGER",
    "Previous_Scores": "INTEGER",
    "Motivation_Level": "TEXT",
    "Internet_Access": "TEXT",
    "Tutoring_Sessions": "INTEGER",
    "Family_Income": "TEXT",
    "Teacher_Quality": "TEXT",
    "School_Type": "TEXT",
    "Peer_Influence": "TEXT",
    "Physical_Activity": "INTEGER",
    "Learning_Disabilities": "TEXT",
    "Parental_Education_Level": "TEXT",
    "Distance_from_Home": "TEXT",
    "Gender": "TEXT",
    "Exam_Score": "INTEGER",
}
CSV_COLUMNS = tuple(CSV_COLUMN_TYPES)


def sqlite_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def number_or_default(value, default=0):
    return int(value) if pd.notna(value) else default


def initialize_database():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    column_definitions = ", ".join(
        f'"{column}" {data_type}'
        for column, data_type in CSV_COLUMN_TYPES.items()
    )
    create_table_sql = (
        "CREATE TABLE IF NOT EXISTS student ("
        "StudentID INTEGER PRIMARY KEY AUTOINCREMENT, "
        "Age INTEGER, "
        f"{column_definitions})"
    )

    with closing(sqlite3.connect(DATABASE_FILE)) as connection:
        with connection:
            connection.execute(create_table_sql)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS app_metadata "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            seed_marker = connection.execute(
                "SELECT value FROM app_metadata WHERE key = ?", ("csv_imported",)
            ).fetchone()
            if seed_marker is None:
                student_count = connection.execute(
                    "SELECT COUNT(*) FROM student"
                ).fetchone()[0]
                if student_count == 0:
                    csv_data = pd.read_csv(DATA_FILE)
                    missing_columns = [
                        column for column in CSV_COLUMNS
                        if column not in csv_data.columns
                    ]
                    if missing_columns:
                        raise ValueError(
                            "CSV is missing required columns: "
                            + ", ".join(missing_columns)
                        )

                    columns_sql = ", ".join(
                        f'"{column}"' for column in CSV_COLUMNS
                    )
                    placeholders = ", ".join("?" for _ in CSV_COLUMNS)
                    insert_sql = (
                        f"INSERT INTO student ({columns_sql}) "
                        f"VALUES ({placeholders})"
                    )
                    source_rows = csv_data[list(CSV_COLUMNS)].astype(object).where(
                        pd.notna(csv_data[list(CSV_COLUMNS)]), None
                    )
                    connection.executemany(
                        insert_sql,
                        [
                            tuple(sqlite_value(value) for value in row)
                            for row in source_rows.itertuples(
                                index=False, name=None
                            )
                        ],
                    )
                connection.execute(
                    "INSERT INTO app_metadata (key, value) VALUES (?, ?)",
                    ("csv_imported", "true"),
                )


def read_student_records():
    with closing(sqlite3.connect(DATABASE_FILE)) as connection:
        return pd.read_sql_query(
            "SELECT * FROM student ORDER BY StudentID", connection
        )


def get_student_record(student_id):
    with closing(sqlite3.connect(DATABASE_FILE)) as connection:
        connection.row_factory = sqlite3.Row
        record = connection.execute(
            "SELECT * FROM student WHERE StudentID = ?", (student_id,)
        ).fetchone()
    return dict(record) if record is not None else None


def add_student_record(gender, age, hours_studied, attendance, exam_score):
    with closing(sqlite3.connect(DATABASE_FILE)) as connection:
        with connection:
            cursor = connection.execute(
                "INSERT INTO student "
                "(Gender, Age, Hours_Studied, Attendance, Exam_Score) "
                "VALUES (?, ?, ?, ?, ?)",
                (gender, age, hours_studied, attendance, exam_score),
            )
            return cursor.lastrowid


def update_student_record(
    student_id, gender, age, hours_studied, attendance, exam_score
):
    with closing(sqlite3.connect(DATABASE_FILE)) as connection:
        with connection:
            cursor = connection.execute(
                "UPDATE student SET Gender = ?, Age = ?, Hours_Studied = ?, "
                "Attendance = ?, Exam_Score = ? WHERE StudentID = ?",
                (gender, age, hours_studied, attendance, exam_score, student_id),
            )
            return cursor.rowcount > 0


def delete_student_record(student_id):
    with closing(sqlite3.connect(DATABASE_FILE)) as connection:
        with connection:
            cursor = connection.execute(
                "DELETE FROM student WHERE StudentID = ?", (student_id,)
            )
            return cursor.rowcount > 0


def load_dataset():
    return add_derived_columns(read_student_records())


def filter_options(data, column):
    values = sorted(data[column].dropna().unique().tolist())
    if data[column].isna().any():
        values.append(MISSING_LABEL)
    return values


def filter_data(data, column, selected_values):
    missing_selected = MISSING_LABEL in selected_values
    regular_values = [value for value in selected_values if value != MISSING_LABEL]
    return data[column].isin(regular_values) | (
        missing_selected & data[column].isna()
    )


def add_filters(data):
    st.sidebar.header("Student filters")
    filters = {
        "Gender": st.sidebar.multiselect(
            "Gender", filter_options(data, "Gender"), default=filter_options(data, "Gender")
        ),
        "Parental_Involvement": st.sidebar.multiselect(
            "Parental involvement",
            filter_options(data, "Parental_Involvement"),
            default=filter_options(data, "Parental_Involvement"),
        ),
        "Access_to_Resources": st.sidebar.multiselect(
            "Access to resources",
            filter_options(data, "Access_to_Resources"),
            default=filter_options(data, "Access_to_Resources"),
        ),
        "Motivation_Level": st.sidebar.multiselect(
            "Motivation level",
            filter_options(data, "Motivation_Level"),
            default=filter_options(data, "Motivation_Level"),
        ),
    }

    mask = pd.Series(True, index=data.index)
    for column, selected_values in filters.items():
        mask &= filter_data(data, column, selected_values)
    return data.loc[mask].copy()


def display_numpy_pandas_analysis(data):
    st.header("NumPy & Pandas analysis")
    st.caption(
        "Summary calculations and data-quality details for all student records."
    )
    summary = calculate_analysis_summary(data)

    metrics = st.columns(3)
    metrics[0].metric(
        "Mean exam score",
        f"{summary['mean_exam_score']:.2f}"
        if pd.notna(summary["mean_exam_score"])
        else "N/A",
    )
    metrics[1].metric(
        "Median exam score",
        f"{summary['median_exam_score']:.2f}"
        if pd.notna(summary["median_exam_score"])
        else "N/A",
    )
    metrics[2].metric(
        "Exam score standard deviation",
        f"{summary['std_exam_score']:.2f}"
        if pd.notna(summary["std_exam_score"])
        else "N/A",
    )

    metrics = st.columns(3)
    metrics[0].metric(
        "Minimum study hours",
        f"{summary['minimum_hours']:.0f}"
        if pd.notna(summary["minimum_hours"])
        else "N/A",
    )
    metrics[1].metric(
        "Maximum study hours",
        f"{summary['maximum_hours']:.0f}"
        if pd.notna(summary["maximum_hours"])
        else "N/A",
    )
    metrics[2].metric(
        "Students scoring above 80",
        f"{summary['students_above_80']:,}",
    )

    st.subheader("First 10 student records")
    st.dataframe(data.head(10), width="stretch", hide_index=True)

    st.subheader("Pandas data-quality summary")
    schema = pd.DataFrame(
        {
            "Column": data.columns,
            "Data type": data.dtypes.astype(str).to_numpy(),
            "Missing values": data.isna().sum().to_numpy(),
        }
    )
    st.dataframe(schema, width="stretch", hide_index=True)


def display_statistics(data):
    st.subheader("Student statistics")
    st.caption("These statistics use all student records, regardless of filters.")
    average_score = data["Exam_Score"].mean()
    average_attendance = data["Attendance"].mean()
    average_study_hours = data["Hours_Studied"].mean()

    columns = st.columns(4)
    columns[0].metric("Students", f"{len(data):,}")
    columns[1].metric(
        "Average exam score",
        f"{average_score:.2f}" if pd.notna(average_score) else "N/A",
    )
    columns[2].metric(
        "Average attendance",
        f"{average_attendance:.2f}" if pd.notna(average_attendance) else "N/A",
    )
    columns[3].metric(
        "Average study hours",
        f"{average_study_hours:.2f}" if pd.notna(average_study_hours) else "N/A",
    )


def display_visualizations(data):
    st.subheader("Visualizations")
    left, right = st.columns(2)

    with left:
        st.markdown("**Average exam score by gender**")
        if data.empty:
            st.info("No records match the selected filters.")
        else:
            averages = data.groupby("Gender", dropna=False)["Exam_Score"].mean()
            figure, axis = plt.subplots()
            axis.bar(averages.index.fillna(MISSING_LABEL).astype(str), averages.values)
            axis.set_ylabel("Average exam score")
            axis.set_xlabel("Gender")
            axis.set_ylim(bottom=0)
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

    with right:
        st.markdown("**Student distribution by performance category**")
        category_counts = data["performance_category"].value_counts()
        if category_counts.empty:
            st.info("No performance categories to display.")
        else:
            figure, axis = plt.subplots()
            axis.pie(
                category_counts.values,
                labels=category_counts.index,
                autopct="%1.1f%%",
                startangle=90,
            )
            axis.axis("equal")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

    with left:
        st.markdown("**Distribution of exam scores**")
        scores = data["Exam_Score"].dropna()
        if scores.empty:
            st.info("No exam scores to display.")
        else:
            figure, axis = plt.subplots()
            axis.hist(scores, bins=20, edgecolor="black")
            axis.set_xlabel("Exam score")
            axis.set_ylabel("Number of students")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

    with right:
        st.markdown("**Study hours and exam scores**")
        points = data[["Hours_Studied", "Exam_Score"]].dropna()
        if points.empty:
            st.info("No study-hour and exam-score records to display.")
        else:
            figure, axis = plt.subplots()
            axis.scatter(points["Hours_Studied"], points["Exam_Score"], alpha=0.5)
            axis.set_xlabel("Hours studied")
            axis.set_ylabel("Exam score")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)


def display_parental_involvement_summary(data):
    st.subheader("Average exam score by parental involvement")
    summary = (
        data.groupby("Parental_Involvement", dropna=False)
        .agg(
            Average_Exam_Score=("Exam_Score", "mean"),
            Student_Count=("Exam_Score", "count"),
        )
        .reset_index()
    )
    summary["Parental_Involvement"] = summary["Parental_Involvement"].fillna(
        MISSING_LABEL
    )
    st.dataframe(
        summary.rename(
            columns={
                "Parental_Involvement": "Parental involvement",
                "Average_Exam_Score": "Average exam score",
                "Student_Count": "Students",
            }
        ).round({"Average exam score": 2}),
        width="stretch",
        hide_index=True,
    )


def display_student_database():
    st.header("Student database")
    st.caption(
        "Student records are stored in SQLite. CSV records receive generated IDs; "
        "their age is unknown because the CSV has no Age column."
    )

    st.subheader("Add a student")
    with st.form("add_student_form", clear_on_submit=True):
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        age = st.number_input("Age", min_value=1, max_value=120, value=18, step=1)
        hours_studied = st.number_input(
            "Hours studied", min_value=0, value=0, step=1
        )
        attendance = st.number_input(
            "Attendance", min_value=0, max_value=100, value=0, step=1
        )
        exam_score = st.number_input(
            "Exam score", min_value=0, max_value=100, value=0, step=1
        )
        add_submitted = st.form_submit_button("Add student")

    if add_submitted:
        student_id = add_student_record(
            gender, age, hours_studied, attendance, exam_score
        )
        st.session_state["searched_student_id"] = student_id
        st.success(f"Added student with ID {student_id}.")

    records = read_student_records()
    if records.empty:
        st.info("There are no student records to update or delete yet.")
    else:
        student_ids = records["StudentID"].astype(int).tolist()

        st.subheader("Update a student")
        selected_id = st.selectbox(
            "Student ID to update", student_ids, key="update_student_id"
        )
        selected_record = records.loc[
            records["StudentID"] == selected_id
        ].iloc[0]
        gender_options = sorted(
            set(records["Gender"].dropna().astype(str).tolist())
            | {"Female", "Male", "Other"}
        )
        current_gender = selected_record["Gender"]
        if pd.isna(current_gender):
            current_gender = gender_options[0]
        age_is_known = st.checkbox(
            "Age is known",
            value=pd.notna(selected_record["Age"]),
            key=f"update_age_known_{selected_id}",
        )
        age_value = (
            int(selected_record["Age"])
            if pd.notna(selected_record["Age"])
            else 18
        )

        with st.form(f"update_student_form_{selected_id}"):
            updated_gender = st.selectbox(
                "Gender",
                gender_options,
                index=gender_options.index(current_gender),
                key=f"update_gender_{selected_id}",
            )
            updated_age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=age_value,
                step=1,
                disabled=not age_is_known,
                key=f"update_age_{selected_id}",
            )
            updated_hours = st.number_input(
                "Hours studied",
                min_value=0,
                
                value=number_or_default(selected_record["Hours_Studied"]),
                step=1,
                
                key=f"update_hours_{selected_id}",
            )
            updated_attendance = st.number_input(
                "Attendance",
                min_value=0,
                max_value=100,
                value=number_or_default(selected_record["Attendance"]),
                step=1,
                key=f"update_attendance_{selected_id}",
            )
            updated_score = st.number_input(
                "Exam score",
                min_value=0,
                max_value=100,
                value=number_or_default(selected_record["Exam_Score"]),
                step=1,
                key=f"update_score_{selected_id}",
            )
            update_submitted = st.form_submit_button("Update student")

        if update_submitted:
            updated = update_student_record(
                selected_id,
                updated_gender,
                updated_age if age_is_known else None,
                updated_hours,
                updated_attendance,
                updated_score,
            )
            if updated:
                st.session_state["searched_student_id"] = selected_id
                st.success(f"Updated student with ID {selected_id}.")
            else:
                st.error(f"No student found with ID {selected_id}.")

        st.subheader("Delete a student")
        with st.form("delete_student_form"):
            delete_id = st.selectbox(
                "Student ID to delete", student_ids, key="delete_student_id"
            )
            delete_submitted = st.form_submit_button("Delete student")

        if delete_submitted:
            deleted = delete_student_record(delete_id)
            if deleted:
                if st.session_state.get("searched_student_id") == delete_id:
                    del st.session_state["searched_student_id"]
                st.success(f"Deleted student with ID {delete_id}.")
            else:
                st.error(f"No student found with ID {delete_id}.")

    st.subheader("Search by student ID")
    with st.form("search_student_form"):
        search_id = st.number_input(
            "Student ID", min_value=1, value=1, step=1, key="search_student_id"
        )
        search_submitted = st.form_submit_button("Search")

    if search_submitted:
        st.session_state["searched_student_id"] = int(search_id)

    searched_id = st.session_state.get("searched_student_id")
    if searched_id is not None:
        searched_record = get_student_record(searched_id)
        if searched_record is None:
            st.warning(f"No student found with ID {searched_id}.")
        else:
            st.markdown(f"**Student record: ID {searched_id}**")
            st.dataframe(
                pd.DataFrame([searched_record]),
                width="stretch",
                hide_index=True,
            )

    st.subheader("All student records")
    st.dataframe(
        read_student_records(),
        width="stretch",
        height=400,
        hide_index=True,
    )


def main():
    st.set_page_config(page_title="Student Performance Dashboard", layout="wide")
    st.title("Student Performance Dashboard")
    st.caption("Filter the student dataset to explore academic performance.")

    if not DATA_FILE.is_file():
        st.error(f"Dataset not found: {DATA_FILE}")
        st.stop()

    initialize_database()
    data = load_dataset()
    analysis_tab, dashboard_tab, database_tab = st.tabs(
        ["NumPy & Pandas", "Exploration & Visualization", "SQLite Database"]
    )
    with analysis_tab:
        display_numpy_pandas_analysis(data)

    with dashboard_tab:
        filtered_data = add_filters(data)
        display_statistics(data)
        display_visualizations(filtered_data)
        display_parental_involvement_summary(filtered_data)

        st.subheader("Download filtered records")
        st.download_button(
            label="Download CSV",
            data=filtered_data.to_csv(index=False).encode("utf-8"),
            file_name="filtered_student_records.csv",
            mime="text/csv",
        )

    with database_tab:
        display_student_database()


if __name__ == "__main__":
    main()
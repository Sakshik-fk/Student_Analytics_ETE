import pandas as pd
import numpy as np
from pathlib import Path

def load_dataset(file_path):
    try:
        data = pd.read_csv(file_path)
        return data
    except FileNotFoundError:
        print("File not found.")
        return None
    except pd.errors.EmptyDataError:
        print("No data in file.")
        return None
    
def display_first_10_records(data):
    print(data.head(10))


def display_dataset_info(data):
    print(data.info())

def handle_missing_values(data):
    print("Number of missing values:")
    print(data.isnull().sum())

    numeric_columns = data.select_dtypes(include="number").columns
    data[numeric_columns] = data[numeric_columns].fillna(data[numeric_columns].mean())

    categorical_columns = data.select_dtypes(exclude="number").columns
    for column in categorical_columns:
        if data[column].isnull().any():
            data[column] = data[column].fillna(data[column].mode().iloc[0])

    print("Mean values filled the missing values:")
    print(data.isnull().sum())
    return data

def add_derived_columns(data):
    data["study_efficiency"] = data["Exam_Score"].div(
        data["Hours_Studied"].where(data["Hours_Studied"].ne(0))
    )

    scores = data["Exam_Score"]
    data["performance_category"] = pd.Series(
        pd.NA, index=data.index, dtype="string"
    )
    data.loc[scores.notna() & scores.ge(80), "performance_category"] = "excellent"
    data.loc[scores.ge(60) & scores.lt(80), "performance_category"] = "good"
    data.loc[scores.lt(60), "performance_category"] = "needs improvement"
    return data

def calculate_analysis_summary(data):
    scores = pd.to_numeric(data["Exam_Score"], errors="coerce").dropna().to_numpy()
    hours = pd.to_numeric(data["Hours_Studied"], errors="coerce").dropna().to_numpy()

    return {
        "mean_exam_score": float(np.mean(scores)) if scores.size else np.nan,
        "median_exam_score": float(np.median(scores)) if scores.size else np.nan,
        "std_exam_score": float(np.std(scores)) if scores.size else np.nan,
        "minimum_hours": float(np.min(hours)) if hours.size else np.nan,
        "maximum_hours": float(np.max(hours)) if hours.size else np.nan,
        "students_above_80": int(np.count_nonzero(scores > 80)),
    }

def calculate_stats(data):
    print("Mean of Exam_Score: ", np.mean(data['Exam_Score']))
    print("Median of Exam_Score: ", np.median(data['Exam_Score']))
    print("Standard deviation of Exam_Score: ", np.std(data['Exam_Score']))

def calculate_min_max(data):
    print("Minimum value of Hours_Studied: ", np.min(data['Hours_Studied']))
    print("Maximum value of Hours_Studied: ", np.max(data['Hours_Studied']))

def calculate_above_80(data):
    print("Number of students scoring above 80 in Exam_Score: ", len(data[data['Exam_Score'] > 80]))

def main():
    file_path = Path(__file__).with_name("StudentPerformanceFactors.csv")
    data = load_dataset(file_path)
    if data is not None:
        display_dataset_info(data)
        data = handle_missing_values(data)
        data = add_derived_columns(data)
        display_first_10_records(data)
        calculate_stats(data)
        calculate_min_max(data)
        calculate_above_80(data)

if __name__ == "__main__":
    main()
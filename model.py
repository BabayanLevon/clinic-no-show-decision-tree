import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

df = pd.read_csv("clinic_appointments.csv")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print(df["no_show"].value_counts())

y = df["no_show"]
X = df.drop(columns=["no_show"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("Training size:", len(X_train))
print("Testing size:", len(X_test))
print("Training no-show rate:", (y_train == "no-show").mean())
print("Testing no-show rate:", (y_test == "no-show").mean())

tree = DecisionTreeClassifier(
    max_depth=3, min_samples_leaf=10, random_state=42
)
tree.fit(X_train, y_train)

feature_names = list(X.columns)
print(export_text(tree, feature_names=feature_names))

used_features = []
for feature_index in tree.tree_.feature:
    if feature_index >= 0:
        name = feature_names[feature_index]
        if name not in used_features:
            used_features.append(name)
print("Features used, starting with the root:", used_features)

print("Training accuracy:", tree.score(X_train, y_train))
print("Testing accuracy:", tree.score(X_test, y_test))

plt.figure(figsize=(16, 8))
plot_tree(
    tree,
    feature_names=feature_names,
    class_names=list(tree.classes_),
    filled=True,
)
plt.tight_layout()
plt.savefig("decision_tree.png")
plt.close()

labels = ["checked-in", "no-show"]
baseline_pred = ["checked-in"] * len(y_test)
v1_pred = tree.predict(X_test)


def print_metrics(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    print(name)
    print("TN, FP, FN, TP:", tn, fp, fn, tp)
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print(
        "Precision (no-show):",
        precision_score(y_true, y_pred, pos_label="no-show", zero_division=0),
    )
    print(
        "Recall (no-show):",
        recall_score(y_true, y_pred, pos_label="no-show", zero_division=0),
    )


print_metrics("Baseline", y_test, baseline_pred)
print_metrics("v1", y_test, v1_pred)
print(
    "v1 training accuracy:",
    accuracy_score(y_train, tree.predict(X_train)),
    "v1 test accuracy:",
    accuracy_score(y_test, v1_pred),
)


def appointment_row(
    lead_time_days,
    prior_no_shows,
    age,
    distance_miles,
    sms_reminder,
    new_patient,
    appointment_hour,
):
    return pd.DataFrame(
        [[
            lead_time_days,
            prior_no_shows,
            age,
            distance_miles,
            sms_reminder,
            new_patient,
            appointment_hour,
        ]],
        columns=feature_names,
    )


def decide_appointment(
    lead_time_days,
    prior_no_shows,
    age,
    distance_miles,
    sms_reminder,
    new_patient,
    appointment_hour,
):
    row = appointment_row(
        lead_time_days,
        prior_no_shows,
        age,
        distance_miles,
        sms_reminder,
        new_patient,
        appointment_hour,
    )
    prediction = tree.predict(row)[0]
    if prediction == "no-show":
        return "Overbook"
    return "Hold"


def split_conditions(row):
    node_indicator = tree.decision_path(row)
    leaf_id = tree.apply(row)[0]
    node_ids = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]
    conditions = []
    for node_id in node_ids:
        if node_id == leaf_id:
            continue
        feature_index = tree.tree_.feature[node_id]
        threshold = tree.tree_.threshold[node_id]
        feature_name = feature_names[feature_index]
        value = row.iloc[0, feature_index]
        if value <= threshold:
            conditions.append(f"{feature_name} <= {threshold:.2f}")
        else:
            conditions.append(f"{feature_name} > {threshold:.2f}")
    return conditions


appointments = {
    "D": {
        "lead_time_days": 21,
        "prior_no_shows": 1,
        "age": 27,
        "distance_miles": 9.5,
        "sms_reminder": 0,
        "new_patient": 1,
        "appointment_hour": 15,
    },
    "E": {
        "lead_time_days": 3,
        "prior_no_shows": 0,
        "age": 61,
        "distance_miles": 2.0,
        "sms_reminder": 1,
        "new_patient": 0,
        "appointment_hour": 9,
    },
}

for name, features in appointments.items():
    row = appointment_row(**features)
    print(name)
    print("Predicted class:", tree.predict(row)[0])
    print("Decision:", decide_appointment(**features))
    print("Leaf node ID:", tree.apply(row)[0])
    print("Split conditions:", " -> ".join(split_conditions(row)))

TN_VALUE = 0
FP_VALUE = -60
FN_VALUE = -120
TP_VALUE = 0


def total_value(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    return tn * TN_VALUE + fp * FP_VALUE + fn * FN_VALUE + tp * TP_VALUE


baseline_total = total_value(y_test, baseline_pred)
v1_total = total_value(y_test, v1_pred)
n_test = len(y_test)
baseline_per_appointment = baseline_total / n_test
v1_per_appointment = v1_total / n_test
improvement_total = v1_total - baseline_total
improvement_per_appointment = v1_per_appointment - baseline_per_appointment

assumed_appointments_per_year = 10000
annual_improvement = improvement_per_appointment * assumed_appointments_per_year

print("Baseline total value:", baseline_total)
print("v1 total value:", v1_total)
print("Baseline value per appointment:", baseline_per_appointment)
print("v1 value per appointment:", v1_per_appointment)
print("Improvement in total value:", improvement_total)
print("Improvement per appointment:", improvement_per_appointment)
print(
    "Estimated annual improvement (assumption: 10,000 appointments per year):",
    annual_improvement,
)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main():
    df = pd.read_csv("titanic.csv")

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df = df.drop(columns=["Cabin"])

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])
    df["Embarked"] = le.fit_transform(df["Embarked"])

    df = df.drop(columns=["Name", "Ticket", "PassengerId"])

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Dataset successfully preprocessed.")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nTraining Random Forest model...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    rf_accuracy = accuracy_score(y_test, rf_pred)
    print("\nRandom Forest Model Performance:")
    print("The accuracy of the Random Forest model is:", round(rf_accuracy * 100, 2), "%")
    print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
    print("Classification Report:\n", classification_report(y_test, rf_pred))

    print("\nScaling data for Logistic Regression...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training Logistic Regression model...")
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)

    lr_accuracy = accuracy_score(y_test, lr_pred)
    print("\nLogistic Regression Model Performance:")
    print("The accuracy of the Logistic Regression model is:", round(lr_accuracy * 100, 2), "%")
    print("Confusion Matrix:\n", confusion_matrix(y_test, lr_pred))
    print("Classification Report:\n", classification_report(y_test, lr_pred))

    print("\nInterpretation:")
    print("0 means the passenger did NOT survive.")
    print("1 means the passenger survived.")
    print("Higher accuracy indicates better prediction performance.")

if __name__ == "__main__":
    main()

import pandas as pd
import numpy
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from config import DATA_DIR, PROJECT_ROOT
import seaborn as sns
import matplotlib.pyplot as plt

data = DATA_DIR / "internet_service_churn.csv"
class Model:
    def __init__(self, model=RandomForestClassifier(n_estimators=300, min_samples_split=3, min_samples_leaf=3, max_features='sqrt', max_depth=30, bootstrap=False)):
        self.model = model

    def train_model(self, data=data, target_column="churn"):
        frame = pd.read_csv(data)
        X = frame.drop(columns=[target_column])
        y = frame[target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            train_size=0.8,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

        pipeline = make_pipeline(self.model)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        report = classification_report(y_test, predictions)
        matrix = confusion_matrix(y_test, predictions)

        print(report)
        print("Confusion matrix:")
        print(matrix)

        self.model = pipeline
        self.confusion_matrix = matrix
        return pipeline, report, matrix
    
    def plot_conf_mtx(self):
        sns.heatmap(data=self.confusion_matrix, cmap="twilight", annot=True, fmt="d")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.show()

model = Model()
model.train_model()

model.plot_conf_mtx()
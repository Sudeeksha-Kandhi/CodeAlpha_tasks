"""
Iris flower classification using the sklearn iris dataset.

The script trains a K-Nearest Neighbors model, evaluates accuracy,
exports the dataset to CSV, and saves visualizations as images.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def display_or_save_plot(filename=None, show=False):
    if filename:
        try:
            plt.savefig(filename, bbox_inches='tight')
        except Exception:
            pass

    if show:
        try:
            plt.show(block=False)
            plt.pause(0.001)
        except Exception:
            pass

    plt.close()


def main():
    # Load dataset
    iris = load_iris()

    # Create dataframe
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    # Add readable species names
    df['species'] = iris.target_names[iris.target]

    # Save and display first 5 rows
    df.to_csv("iris.csv", index=False)
    print(df.head())

    # Visualize dataset and save the result
    try:
        sns.pairplot(df, hue='species')
        display_or_save_plot('pairplot.png')
    except Exception as exc:
        print("Warning: pairplot generation failed:", exc)

    # Features and target
    X = iris.data
    y = iris.target

    # Split dataset with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale features for KNN
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Create model
    model = KNeighborsClassifier(n_neighbors=3)

    # Train model
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print("\nAccuracy:", accuracy)

    # Classification report
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    display_or_save_plot('confusion_matrix.png')

    # Predict new flower
    sample = [[5.1, 3.5, 1.4, 0.2]]
    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)

    print("\nPredicted Flower:", iris.target_names[prediction[0]])


if __name__ == '__main__':
    main()

# iris-training-pipeline.py

from kfp import dsl
from kfp.compiler import Compiler
from kfp.dsl import Input, Output, Dataset, Model, Metrics

# Defining the base image and packages for each component.
# Ensures that the pipeline components have the necessary libraries installed.
PIPELINE_BASE_IMAGE = "python:3.9"
PIPELINE_PACKAGES_TO_INSTALL = ["scikit-learn==1.3.2", "pandas==2.1.0"]


@dsl.component(
    base_image=PIPELINE_BASE_IMAGE,
    packages_to_install=PIPELINE_PACKAGES_TO_INSTALL,
)
def load_and_split_data(
    train_data: Output[Dataset],
    test_data: Output[Dataset],
    train_labels: Output[Dataset],
    test_labels: Output[Dataset],
):
    """Loads the Iris dataset and splits it into training and testing sets."""
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    import pandas as pd

    print("Loading and splitting data...")
    iris = load_iris()
    data = pd.DataFrame(iris.data, columns=iris.feature_names)
    labels = pd.DataFrame(iris.target, columns=["target"])

    # Splitting data
    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.3, random_state=42
    )

    # Saving the outputs to the paths provided by Kubeflow
    x_train.to_csv(train_data.path, index=False)
    x_test.to_csv(test_data.path, index=False)
    y_train.to_csv(train_labels.path, index=False)
    y_test.to_csv(test_labels.path, index=False)
    print("Data successfully loaded and split.")


@dsl.component(
    base_image=PIPELINE_BASE_IMAGE,
    packages_to_install=PIPELINE_PACKAGES_TO_INSTALL,
)
def train_svm_model(
    train_data: Input[Dataset],
    train_labels: Input[Dataset],
    trained_model: Output[Model],
):
    """Trains a Support Vector Machine (SVM) classifier."""
    import pandas as pd
    from sklearn.svm import SVC
    import joblib

    print("Training the SVM model...")
    # Loading data from the input paths
    x_train = pd.read_csv(train_data.path)
    y_train = pd.read_csv(train_labels.path)

    # Initializing and training the model
    model = SVC(gamma="auto", random_state=42)
    model.fit(x_train, y_train.values.ravel())

    # Saving the trained model to the output path
    joblib.dump(model, trained_model.path)
    print(f"Model trained and saved to {trained_model.path}")


@dsl.component(
    base_image=PIPELINE_BASE_IMAGE,
    packages_to_install=PIPELINE_PACKAGES_TO_INSTALL,
)
def evaluate_model(
    test_data: Input[Dataset],
    test_labels: Input[Dataset],
    trained_model: Input[Model],
    metrics: Output[Metrics],
):
    """Evaluates the trained model and logs metrics."""
    import pandas as pd
    import joblib
    from sklearn.metrics import accuracy_score

    print("Evaluating the model...")
    # Loading the model and test data
    model = joblib.load(trained_model.path)
    x_test = pd.read_csv(test_data.path)
    y_test = pd.read_csv(test_labels.path)

    # Making predictions
    predictions = model.predict(x_test)

    # Calculating accuracy
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {accuracy}")

    # Logging the accuracy metric to Kubeflow
    metrics.log_metric("accuracy", round(accuracy, 4))


@dsl.pipeline(
    name="iris-svm-training-pipeline",
    description="A pipeline that trains an SVM classifier on the Iris dataset.",
)
def iris_training_pipeline():
    """Defines the sequence of tasks in the pipeline."""

    # Step 1: Load and split the data
    load_and_split_task = load_and_split_data()

    # Step 2: Train the model using the outputs of the previous step
    train_model_task = train_svm_model(
        train_data=load_and_split_task.outputs["train_data"],
        train_labels=load_and_split_task.outputs["train_labels"],
    )

    # Step 3: Evaluate the trained model
    evaluate_model(
        test_data=load_and_split_task.outputs["test_data"],
        test_labels=load_and_split_task.outputs["test_labels"],
        trained_model=train_model_task.outputs["trained_model"],
    )


# Compiles the pipeline into a YAML file
if __name__ == "__main__":
    compiler = Compiler()
    compiler.compile(
        pipeline_func=iris_training_pipeline,
        package_path="iris-training-pipeline.yaml",
    )
    print(
        "Pipeline compiled successfully to iris-training-pipeline.yaml"
    )
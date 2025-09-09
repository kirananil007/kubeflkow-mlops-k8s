# Setting Up Kubeflow Pipelines on KIND: A Complete Local Development Guide

## Introduction

Machine Learning Operations (MLOps) has become essential for productionizing ML workflows, and Kubeflow stands out as one of the most comprehensive platforms for this purpose. However, getting started with Kubeflow often means dealing with cloud infrastructure costs and complexity. What if you could run a full Kubeflow Pipelines setup right on your MacBook?

In this guide, I'll walk you through setting up Kubeflow Pipelines on a KIND (Kubernetes IN Docker) cluster locally. This approach gives you a lightweight, cost-effective development environment perfect for learning, prototyping, and testing ML pipelines before deploying to production.

## Why KIND for Kubeflow Development?

KIND creates Kubernetes clusters using Docker containers as nodes, making it ideal for local development. Unlike Minikube or other alternatives, KIND is:

- Lightweight and fast to spin up
- Closer to real Kubernetes behavior
- Perfect for CI/CD integration
- Resource-efficient for MacBook development

Combined with Kubeflow Pipelines, you get a powerful ML orchestration platform without cloud dependencies or costs.

## Prerequisites

Before we begin, ensure you have the following installed on your MacBook:

- **Docker Desktop for Mac**: Version 4.0 or higher with at least 8GB RAM allocated
- **kubectl**: Kubernetes command-line tool
- **KIND**: We'll install this if you don't have it
- **Homebrew**: For easy package management
- **Python 3.8+**: For running pipeline examples

Let's verify and install what's needed:

```bash
# Install Homebrew if not present
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install kubectl
brew install kubectl

# Install KIND
brew install kind

# Verify installations
docker --version
kubectl version --client
kind --version
```

## Step 1: Create a KIND Cluster

First, we'll create a KIND cluster configured specifically for Kubeflow. Create a configuration file to ensure adequate resources:

![1. Create kind cluster](images/kubeflow_create_k8scluster.png)


```yaml
# kind-config.yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: aimodel-k8s-cluster
nodes:
- role: control-plane
  kubeadmConfigPatches:
  - |
    kind: InitConfiguration
    nodeRegistration:
      kubeletExtraArgs:
        node-labels: "ingress-ready=true"
  extraPortMappings:
  - containerPort: 30007 # This will be the NodePort for the Kubeflow UI
    hostPort: 8080       # Access it via localhost:8080
    protocol: TCP
```

Now create the cluster:

```bash
# Create the cluster with our configuration
kind create cluster --name aimodel-k8s-cluster --config kind-config.yaml

# Verify cluster is running
kubectl cluster-info --context aimodel-k8s-cluster

# Check nodes are ready
kubectl get nodes
```

## Step 2: Install Kubeflow Pipelines

Kubeflow Pipelines can be installed standalone without the full Kubeflow deployment, which is perfect for local development. We'll use the official manifests:

```bash
# Set the pipeline version
export PIPELINE_VERSION=2.14.0

# Apply the Kubeflow Pipelines manifests
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io

# Deploy Kubeflow Pipelines
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PIPELINE_VERSION"
```
![2. Kubelfow pipeline install](images/kubeflow_pipeline_install.png)

The installation process will take a few minutes. Monitor the deployment:

```bash
# Watch pods being created
kubectl get pods -n kubeflow --watch

# Check when all pods are running (Ctrl+C to exit watch)
kubectl get pods -n kubeflow
```
![3. Kubelfow pipeline pods](images/kubeflow_pipeline_pods.png)

## Step 3: Configure Port Forwarding

Since we're running locally, we'll use port forwarding to access the Kubeflow Pipelines UI:

```bash
# Forward the ML Pipeline UI port
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
```

![4. Kubelfow pipeline portforwarding](images/kubeflow_pipeline_portforward.png)

Keep this terminal window open. You can now access the Kubeflow Pipelines UI at `http://localhost:8080`.


## Step 4: Install the Kubeflow Pipelines SDK

To create and submit pipelines, install the Python SDK:

```bash
# Create a virtual environment (recommended)
python3 -m venv .kfp
source .kfp/bin/activate

# Install the SDK
pip3 install kfp==2.9.0
```

![5. Kubelfow pipeline venv](images/kubeflow_venv_activate.png)

## Step 5: Create Your First Pipeline

Let's create a simple pipeline to test our setup. Create a file named `iris-training-pipeline.py`:

```python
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
```

Run the pipeline:

```bash
python3 iris-training-pipeline.py
```

## Step 6: Uploading the pipeline to kubeflow

![6. Kubelfow run pipeline](images/kubeflow_run_pipeline.png)

### 1. Access the Kubeflow Pipelines UI
- Open your browser and navigate to http://localhost:8080
- Should see the Kubeflow Pipelines dashboard

### 2. Upload the Pipeline
- Click on "Pipelines" in the left sidebar
- Click the "Upload pipeline" button (usually a blue button with an upload icon)
- In the upload dialog:
         
    - Choose "Upload a file"
    - Select a pipeline name: "Iris Training Pipeline"
    - Add a description (optional): "ML pipeline for Iris dataset classification"
    - Click "Choose file" and select the yaml file.
    - Click "Create"

### 3. Create a Run from the Uploaded Pipeline
- After uploading, you'll be redirected to the pipeline details page
- Click "Create run" button
- Configure the run:
         
    - Run name: "iris-training-run-1"
    - Select the other defaults
- Click "Start"

### 4. Monitor the Pipeline Execution
- Once pipeline run is triggered, watch as each component executes.
- Green checkmarks indicate successful completion.
- Click on any component to see its logs and outputs.



## Troubleshooting Common Issues

### 1. Insufficient Resources

If pods are stuck in Pending state:

```bash
# Check resource usage
kubectl top nodes
kubectl describe pod <pod-name> -n kubeflow

# Increase Docker Desktop resources:
# Docker Desktop → Preferences → Resources
# Recommended: 4 CPUs, 8GB RAM minimum
```

### 2. Pipeline UI Not Loading

```bash
# Check if the UI service is running
kubectl get svc -n kubeflow ml-pipeline-ui

# Restart port forwarding
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80 --address='0.0.0.0'
```

### 3. Storage Issues

KIND uses local storage by default. For persistent storage:

```bash
# Check PVC status
kubectl get pvc -n kubeflow

# If PVCs are pending, check storage class
kubectl get storageclass
```

### 4. Connection Refused Errors

```bash
# Ensure all pods are running
kubectl get pods -n kubeflow | grep -v Running

# Check logs for failing pods
kubectl logs -n kubeflow <pod-name>

# Restart problematic pods
kubectl delete pod -n kubeflow <pod-name>
```

## Performance Optimization Tips

1. **Resource Allocation**: Ensure Docker Desktop has sufficient resources (8GB+ RAM recommended)

2. **Component Caching**: Kubeflow caches component outputs. Design components to be deterministic for better cache utilization.

3. **Pipeline Optimization**: Break down large components into smaller, reusable ones for better parallelization.

## Cleaning Up

When you're done experimenting, clean up resources:

```bash
# Delete the KIND cluster
kind delete cluster --name aimodel-k8s-cluster

# Remove Docker volumes (optional)
docker volume prune

# Deactivate Python environment
deactivate
```

## Next Steps

Now that you have Kubeflow Pipelines running locally, you can:

1. **Experiment with Complex Pipelines**: Try integrating real ML frameworks like TensorFlow or PyTorch
2. **Test Pipeline Patterns**: Implement conditional execution, parallel processing, and pipeline loops
3. **Develop Custom Components**: Create reusable components for your team
4. **Integration Testing**: Test pipelines locally before deploying to production
5. **Learn Advanced Features**: Explore pipeline metrics, visualizations, and artifact passing

## Conclusion

Setting up Kubeflow Pipelines on KIND provides a powerful, cost-effective way to develop and test ML workflows locally. This setup eliminates the complexity and cost of cloud infrastructure while giving you a realistic Kubernetes environment for MLOps development.

The combination of KIND's simplicity and Kubeflow's capabilities creates an ideal playground for learning MLOps concepts, prototyping pipelines, and developing production-ready workflows. Whether you're a data scientist learning MLOps or an engineer building ML infrastructure, this local setup accelerates your development cycle.

Remember that while this setup is perfect for development and testing, production deployments should use managed Kubernetes services with appropriate resources, monitoring, and security configurations.

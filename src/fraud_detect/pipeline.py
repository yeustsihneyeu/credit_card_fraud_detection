import os

from sagemaker.inputs import TrainingInput
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.session import Session
from sagemaker.workflow.steps import TrainingStep
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.serverless.serverless_inference_config import ServerlessInferenceConfig
from sagemaker.workflow.model_step import ModelStep


TRAINING_DATA_S3_URI = os.environ["TRAINING_DATA_S3_URI"]

TRAINING_ENV_KEYS = [
    "FRAUD_VERIFICATION_THRESHOLD",
    "FRAUD_BLOCKED_THRESHOLD",
    "MLP_HIDDEN_LAYER_SIZES",
    "MLP_ACTIVATION",
    "MLP_ALPHA",
    "MLP_BATCH_SIZE",
    "MLP_LEARNING_RATE_INIT",
    "MLP_MAX_ITER",
    "MLP_EARLY_STOPPING",
    "MLP_RANDOM_STATE",
    "SMOTE_SAMPLING_STRATEGY",
    "SMOTE_K_NEIGHBORS",
    "SMOTE_RANDOM_STATE",
]

training_environment = {
    key: os.environ[key]
    for key in TRAINING_ENV_KEYS
    if key in os.environ
}

session = Session()

role = os.environ["SAGEMAKER_PIPELINE_ROLE_ARN"]

# Training step
sklearn_estimator = SKLearn(
    entry_point="fraud_detect/train.py",
    source_dir="src",
    role=role,
    instance_count=1,
    framework_version="1.2-1",
    py_version="py3",
    instance_type="ml.m5.large",
    base_job_name="fraud-train",
    environment=training_environment,
    sagemaker_session=session,
)


train_step = TrainingStep(
    name="FraudDetectionTrain",
    estimator=sklearn_estimator,
    inputs={
        "training": TrainingInput(
            s3_data=TRAINING_DATA_S3_URI,
            content_type="text/csv",
        )
    },
)

# CreateModel
inference_model = SKLearnModel(
    model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts, # type: ignore
    role=role,
    entry_point="fraud_detect/inference.py",
    source_dir="src",
    framework_version="1.2-1",
    py_version="py3",
    sagemaker_session=session,
)

serverless_config = ServerlessInferenceConfig(
    memory_size_in_mb=2048,
    max_concurrency=2,
)

create_model_step_args = inference_model.create(
    serverless_inference_config=serverless_config,
)

create_model_step = ModelStep(
    name="CreateServerlessModel",
    step_args=create_model_step_args, # type: ignore
)

pipeline = Pipeline(
    name="FraudDetectionPipeline",
    steps=[train_step, create_model_step],
    sagemaker_session=session
)


if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    pipeline.start()

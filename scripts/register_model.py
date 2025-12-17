#!/usr/bin/env python3
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.identity import DefaultAzureCredential

# Connect to Azure ML workspace
credential = DefaultAzureCredential()
ml_client = MLClient(
    credential=credential,
    subscription_id="6ec05ffa-814c-43be-980d-e40f9957ef35",
    resource_group_name="azure-final",
    workspace_name="azure-ml-wc"
)

# Get the pipeline job to find the child train job name
print("Fetching pipeline job...")
pipeline_job = ml_client.jobs.get("loving_ant_xp7wkr8drx")

# Get the child train job name
train_job_name = pipeline_job.properties['jobs']['train']['name']
print(f"Train job name: {train_job_name}")

# Register model from the train step's output using the child job name
print("Registering model...")
model = Model(
    name="got-house-model",
    version="1",
    description="House affiliation classifier trained via full pipeline",
    type="custom_model",
    path=f"azureml://jobs/{train_job_name}/outputs/model_output"
)

registered_model = ml_client.models.create_or_update(model)
print(f"✅ Model registered: {registered_model.name}:{registered_model.version}")
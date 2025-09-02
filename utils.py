# utils.py
import os
import json

ARTIFACT_DIR = "artifacts"
PIPELINE_PATH = os.path.join(ARTIFACT_DIR, "pipeline.pkl")
METADATA_PATH = os.path.join(ARTIFACT_DIR, "metadata.json")

def load_metadata():
    with open(METADATA_PATH, "r") as f:
        return json.load(f)

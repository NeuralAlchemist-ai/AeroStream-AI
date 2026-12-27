from dataclasses import dataclass, field
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Type, List

@dataclass
class PipelineConfig:
    data_path: str = "./datasets"
    dataset_name: str = "FD003"
    random_state: int = 42
    num_clusters: int = 6
    url: str = field(default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://172.17.0.1:8080"))
    window_size: int = 10

    cluster_model_class: Type = KMeans
    scaler_class: Type = StandardScaler
    sensor_cols: List[str] = field(default_factory=lambda: [f'sensor{i}' for i in range(1, 22)])
    
    @property
    def model_uri(self):
        
        env_name = os.getenv("MLFLOW_MODEL_NAME") or os.getenv("MODEL_NAME")
        model_name = env_name or f"RUL_Pipeline_{self.dataset_name}"
        model_version = os.getenv("MLFLOW_MODEL_VERSION")
        if model_version:
            return f"models:/{model_name}/{model_version}"
        return f"models:/{model_name}/1"

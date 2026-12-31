from dataclasses import dataclass, field
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Optional, Type, List

DATASET_CLUSTERS = {
    "FD001": 1,
    "FD002": 6,
    "FD003": 1,
    "FD004": 6,
}

@dataclass
class PipelineConfig:
    data_path: str = "./datasets"
    dataset_name: str = "FD003"
    random_state: int = 42
    num_clusters: Optional[int] = None
    url: str = field(default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://172.17.0.1:8080"))
    window_size: int = 10

    cluster_model_class: Type = KMeans
    scaler_class: Type = StandardScaler
    sensor_cols: List[str] = field(default_factory=lambda: [f'sensor{i}' for i in range(1, 22)])

    def __post_init__(self):
        if self.num_clusters is None:
            self.num_clusters = DATASET_CLUSTERS.get(self.dataset_name, 6)
    
    @property
    def model_uri(self):
        
        env_name = os.getenv("MLFLOW_MODEL_NAME") or os.getenv("MODEL_NAME")
        model_name = env_name or f"RUL_Pipeline_{self.dataset_name}"
        model_version = os.getenv("MLFLOW_MODEL_VERSION")
        if model_version:
            return f"models:/{model_name}/{model_version}"
        return f"models:/{model_name}/1"

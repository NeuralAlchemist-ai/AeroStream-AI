# simulator.py
import time
import pandas as pd
import requests
from config import PipelineConfig                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  port PipelineConfig

config = PipelineConfig()
API_URL = "http://localhost:8000/stream_predict"

CMAPSS_COLUMNS = [
    "unit_number", "cycle", "setting1", "setting2", "setting3"
] + config.sensor_cols

def run_simulation(file_path: str, speed_seconds: float = 0.5):
    print(f"Loading C-MAPSS data from {file_path}...")
    
    df = pd.read_csv(file_path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    
    print(f" Find {len(df)} notes. Start data streaming simulation")
    print("Press Ctrl+C to stop.\n" + "="*50)

    for index, row in df.iterrows():
        unit_num = int(row["unit_number"])
        cycle = int(row["cycle"])
        
        sensors_dict = {sensor: float(row[sensor]) for sensor in config.sensor_cols}
        
        payload = {
            "unit_number": unit_num,
            "cycle": cycle,
            "setting1": float(row["setting1"]),
            "setting2": float(row["setting2"]),
            "setting3": float(row["setting3"]),
            "sensors": sensors_dict
        }
        
        try:
            response = requests.post(API_URL, json=payload)
            
            if response.status_code == 200:
                data = response.json()
                status = data.get("status")
                
                if status == "predicted":
                    print(f"Engine #{unit_num:03d} | Cycle {cycle:03d} -> [Predict RUL: {data['prediction']:.2f} cycles]")
                else:
                    print(f"Engine #{unit_num:03d} | Cycle {cycle:03d} -> {data['status']}")
            else:
                print(f"API Error ({response.status_code}): {response.text}")
                
        except requests.exceptions.ConnectionError:
            print("Server FastAPI is not available! Check if uvicorn is running")
            time.sleep(2)
            continue

        time.sleep(speed_seconds)

if __name__ == "__main__":
    PATH_TO_TEST_DATA = "datasets/test_FD003.txt" 
    
    try:
        run_simulation(PATH_TO_TEST_DATA, speed_seconds=0.3)
    except KeyboardInterrupt:
        print("\nSimulation stopped by user. Exiting...")

from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class DynamicSensorSelector(BaseEstimator, TransformerMixin):
    def __init__(self, config, threshold=1e-5):
        self.config = config
        self.threshold = threshold
        self.dropped_cols_ = []

    def fit(self, X, y=None):
        raw_sensors = [col for col in self.config.sensor_cols if col in X.columns]
        variance = X[raw_sensors].var()
        
        self.dropped_cols_ = variance[variance <= self.threshold].index.tolist()
        return self
    
    def transform(self, X):
        return X.drop(columns=self.dropped_cols_)

class TimeSeriesFeatureGenerator(BaseEstimator, TransformerMixin):
    def __init__(self, window=20):
        self.window = window

    def fit(self, X, y=None):
        return self
    
    def _transform_group(self, group, active_sensors):
        group = group.sort_values('cycle')
        new_cols = {}
        for col in active_sensors:
            series = group[col]
            rolling_mean = series.rolling(self.window, min_periods=1).mean()
            new_cols[f'{col}_rolling_mean'] = rolling_mean
            new_cols[f'{col}_rolling_std'] = series.rolling(self.window, min_periods=1).std().fillna(0)
            new_cols[f'{col}_lag'] = series.shift(self.window).ffill().bfill().fillna(series)
            new_cols[f'{col}_velocity'] = series - rolling_mean
        return pd.concat([group, pd.DataFrame(new_cols, index=group.index)], axis=1)

    def transform(self, X):
        exclude_cols = {'unit_number', 'cycle', 'setting1', 'setting2', 'setting3'}
        active_sensors = [col for col in X.columns if col not in exclude_cols]

        if X['unit_number'].nunique(dropna=False) <= 1:
            return self._transform_group(X, active_sensors).reset_index(drop=True)

        processed_groups = [
            self._transform_group(group, active_sensors)
            for _, group in X.groupby('unit_number')
        ]
        return pd.concat(processed_groups, ignore_index=True)

class RegimeBasedScaler(BaseEstimator, TransformerMixin): 
    def __init__(self, config):
        self.config = config
        self.cluster_model_class = self.config.cluster_model_class
        self.random_state = self.config.random_state
        self.num_clusters = self.config.num_clusters
        self.scaler_class = self.config.scaler_class

        self.cluster_model = None
        self.setting_cols = ['setting1', 'setting2', 'setting3']
        self.scalers_ = {} 

    def fit(self, X, y=None):
        self.scalers_ = {}
        sensor_cols = [col for col in X.columns if col not in self.setting_cols + ['unit_number', 'cycle', 'cluster_label']]

        if self.num_clusters == 1:
            scaler = self.scaler_class()
            if not X.empty:
                scaler.fit(X[sensor_cols])
            self.scalers_[0] = scaler
            return self

        self.cluster_model = self.cluster_model_class(n_clusters=self.num_clusters, random_state=self.random_state)
        labels = self.cluster_model.fit_predict(X[self.setting_cols])

        for cluster in range(self.num_clusters):
            mask = labels == cluster
            x_cluster = X.loc[mask, sensor_cols]

            scaler = self.scaler_class()
            if not x_cluster.empty:
                scaler.fit(x_cluster)
            self.scalers_[cluster] = scaler

        return self
        
    def transform(self, X):
        X_res = X.copy()
        sensor_cols = [c for c in X_res.columns if c not in self.setting_cols + ["cluster_label", "unit_number", "cycle"]]
        X_res[sensor_cols] = X_res[sensor_cols].astype(float)

        if self.num_clusters == 1:
            X_res['cluster_label'] = 0
            if not X_res.empty:
                X_res[sensor_cols] = self.scalers_[0].transform(X_res[sensor_cols])
            return X_res

        labels = self.cluster_model.predict(X_res[self.setting_cols])
        X_res['cluster_label'] = labels

        for cluster in range(self.num_clusters):
            mask = labels == cluster
            if not X_res[mask].empty:
                X_sensors = X_res.loc[mask, sensor_cols]
                if cluster in self.scalers_:
                    scaled_data = self.scalers_[cluster].transform(X_sensors)
                    X_res.loc[mask, sensor_cols] = scaled_data
                    
        return X_res

class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.cols_to_drop = ["unit_number", "cycle", "setting1", "setting2", "setting3", "cluster_label"]

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X.drop(columns=[col for col in self.cols_to_drop if col in X.columns], errors='ignore')
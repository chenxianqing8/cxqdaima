import numpy as np
import pandas as pd
import os
import random
from sklearn.preprocessing import MinMaxScaler

class DataPreprocessor:
    def __init__(self, data_dir='../data'):
        self.data_dir = data_dir
        self.scaler = MinMaxScaler()
    
    def load_ngsim_data(self):
        """加载NGSIM车辆轨迹数据"""
        # 模拟NGSIM数据结构
        data = []
        for i in range(50000):
            data.append({
                'vehicle_id': random.randint(1, 1000),
                'timestamp': i * 0.1,
                'x': random.uniform(0, 1000),
                'y': random.uniform(0, 100),
                'speed': random.uniform(0, 33.33),  # 120km/h = 33.33m/s
                'acceleration': random.uniform(-5, 5),
                'lane_id': random.randint(1, 4)
            })
        return pd.DataFrame(data)
    
    def generate_sumo_data(self):
        """生成SUMO模拟数据"""
        data = []
        for i in range(50000):
            data.append({
                'vehicle_id': random.randint(1001, 2000),
                'timestamp': i * 0.1,
                'x': random.uniform(0, 1000),
                'y': random.uniform(0, 100),
                'speed': random.uniform(0, 33.33),
                'acceleration': random.uniform(-5, 5),
                'lane_id': random.randint(1, 4),
                'task_type': random.choice(['communication', 'computation', 'sensing']),
                'task_priority': random.randint(1, 5),
                'task_data_size': random.uniform(1, 100)
            })
        return pd.DataFrame(data)
    
    def preprocess_data(self, df):
        """数据预处理"""
        # 清洗数据
        df = df.dropna()
        
        # 时序对齐
        df = df.sort_values('timestamp')
        
        # 归一化
        numeric_cols = ['x', 'y', 'speed', 'acceleration', 'task_data_size']
        if 'task_data_size' in df.columns:
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
        else:
            df[numeric_cols[:-1]] = self.scaler.fit_transform(df[numeric_cols[:-1]])
        
        # 添加高斯噪声
        for col in numeric_cols:
            if col in df.columns:
                noise = np.random.normal(0, 0.01, len(df))
                df[col] = df[col] + noise
        
        return df
    
    def merge_datasets(self):
        """合并数据集"""
        ngsim_data = self.load_ngsim_data()
        sumo_data = self.generate_sumo_data()
        
        # 合并数据
        merged_data = pd.concat([ngsim_data, sumo_data], ignore_index=True)
        
        # 预处理
        processed_data = self.preprocess_data(merged_data)
        
        # 确保数据目录存在
        os.makedirs(self.data_dir, exist_ok=True)
        
        # 保存数据
        output_path = os.path.join(self.data_dir, 'processed_data.csv')
        processed_data.to_csv(output_path, index=False)
        
        print(f"数据处理完成，保存到 {output_path}")
        print(f"数据集大小: {len(processed_data)} 条记录")
        
        return processed_data

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.merge_datasets()

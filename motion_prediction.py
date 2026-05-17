import numpy as np
import torch
import torch.nn as nn

class LSTMPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super(LSTMPredictor, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class KalmanFilter:
    def __init__(self, dt=0.1):
        # 状态向量: [x, y, vx, vy]
        self.x = np.zeros(4)
        # 状态转移矩阵
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        # 观测矩阵
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        # 状态协方差矩阵
        self.P = np.eye(4) * 1000
        # 过程噪声协方差矩阵
        self.Q = np.array([
            [0.1, 0, 0, 0],
            [0, 0.1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        # 观测噪声协方差矩阵
        self.R = np.array([
            [1, 0],
            [0, 1]
        ])
    
    def predict(self):
        # 预测状态
        self.x = np.dot(self.F, self.x)
        # 预测协方差
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.x
    
    def update(self, z):
        # 计算残差
        y = z - np.dot(self.H, self.x)
        # 计算残差协方差
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        # 计算卡尔曼增益
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        # 更新状态
        self.x = self.x + np.dot(K, y)
        # 更新协方差
        I = np.eye(4)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)
        return self.x

class MotionPredictor:
    def __init__(self):
        # 初始化LSTM预测模型
        self.lstm_model = LSTMPredictor(input_dim=4, hidden_dim=64, output_dim=4)
        # 初始化卡尔曼滤波器
        self.kalman_filter = KalmanFilter()
    
    def predict_lstm(self, history):
        """使用LSTM预测车辆未来位置和速度"""
        # 转换为张量
        history_tensor = torch.FloatTensor(history).unsqueeze(0)
        # 预测
        with torch.no_grad():
            prediction = self.lstm_model(history_tensor).numpy()[0]
        return prediction
    
    def predict_kalman(self, measurement):
        """使用卡尔曼滤波预测和更新车辆状态"""
        # 预测
        self.kalman_filter.predict()
        # 更新
        state = self.kalman_filter.update(measurement)
        return state
    
    def predict_combined(self, history, measurement):
        """组合LSTM和卡尔曼滤波的预测结果"""
        # 使用LSTM预测
        lstm_pred = self.predict_lstm(history)
        # 使用卡尔曼滤波更新
        kalman_state = self.predict_kalman(measurement)
        
        # 融合预测结果
        # 对于位置，使用卡尔曼滤波的结果（更实时）
        # 对于速度，使用LSTM的预测（更具前瞻性）
        combined_pred = np.array([
            kalman_state[0],  # x位置
            kalman_state[1],  # y位置
            lstm_pred[2],     # x速度
            lstm_pred[3]      # y速度
        ])
        
        return combined_pred

if __name__ == "__main__":
    # 测试运动预测模块
    predictor = MotionPredictor()
    
    # 模拟历史轨迹数据
    history = []
    for i in range(10):
        history.append([i, i*0.5, 1, 0.5])
    
    # 模拟当前测量值
    measurement = [10, 5]
    
    # 测试LSTM预测
    lstm_pred = predictor.predict_lstm(history)
    print(f"LSTM预测: {lstm_pred}")
    
    # 测试卡尔曼滤波
    kalman_state = predictor.predict_kalman(measurement)
    print(f"卡尔曼滤波状态: {kalman_state}")
    
    # 测试组合预测
    combined_pred = predictor.predict_combined(history, measurement)
    print(f"组合预测: {combined_pred}")

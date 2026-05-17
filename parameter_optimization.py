import numpy as np
import torch
import json
import os
from ppo_algorithm import PPOAgent, ResourceAllocationEnv

class ParameterOptimizer:
    def __init__(self):
        self.env = ResourceAllocationEnv()
        self.param_space = {
            'lr': [1e-4, 3e-4, 5e-4],
            'gamma': [0.95, 0.99, 0.995],
            'clip_eps': [0.1, 0.2, 0.3],
            'hidden_dim': [32, 64, 128]
        }
        self.best_params = None
        self.best_score = -float('inf')
    
    def evaluate_params(self, params):
        """评估给定参数组合的性能"""
        agent = PPOAgent(
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            lr=params['lr'],
            gamma=params['gamma'],
            clip_eps=params['clip_eps']
        )
        
        # 替换网络结构以使用指定的隐藏维度
        agent.actor = torch.nn.Sequential(
            torch.nn.Linear(self.env.state_dim, params['hidden_dim']),
            torch.nn.ReLU(),
            torch.nn.Linear(params['hidden_dim'], params['hidden_dim']),
            torch.nn.ReLU(),
            torch.nn.Linear(params['hidden_dim'], self.env.action_dim * 2)
        )
        
        agent.critic = torch.nn.Sequential(
            torch.nn.Linear(self.env.state_dim, params['hidden_dim']),
            torch.nn.ReLU(),
            torch.nn.Linear(params['hidden_dim'], params['hidden_dim']),
            torch.nn.ReLU(),
            torch.nn.Linear(params['hidden_dim'], 1)
        )
        
        # 训练代理
        total_reward = 0
        episodes = 100
        
        for episode in range(episodes):
            state = self.env.reset()
            episode_reward = 0
            
            for step in range(100):
                action, log_prob = agent.get_action(state)
                next_state, reward, done = self.env.step(state, action)
                
                # 计算价值
                value = agent.critic(torch.FloatTensor(state)).item()
                
                # 简单的训练更新
                agent.update([state], [action], [log_prob], [reward], [value])
                
                state = next_state
                episode_reward += reward
                
                if done:
                    break
            
            total_reward += episode_reward
        
        avg_reward = total_reward / episodes
        return avg_reward
    
    def grid_search(self):
        """执行网格搜索找到最佳参数"""
        import itertools
        
        # 生成所有参数组合
        param_combinations = list(itertools.product(
            self.param_space['lr'],
            self.param_space['gamma'],
            self.param_space['clip_eps'],
            self.param_space['hidden_dim']
        ))
        
        print(f"开始网格搜索，共 {len(param_combinations)} 个参数组合")
        
        for i, (lr, gamma, clip_eps, hidden_dim) in enumerate(param_combinations):
            params = {
                'lr': lr,
                'gamma': gamma,
                'clip_eps': clip_eps,
                'hidden_dim': hidden_dim
            }
            
            print(f"评估参数组合 {i+1}/{len(param_combinations)}: {params}")
            score = self.evaluate_params(params)
            
            if score > self.best_score:
                self.best_score = score
                self.best_params = params
                print(f"找到更好的参数: {params}, 得分: {score:.4f}")
        
        # 保存最佳参数
        self._save_best_params()
        return self.best_params, self.best_score
    
    def _save_best_params(self):
        """保存最佳参数"""
        results_dir = os.path.join('models', 'params')
        os.makedirs(results_dir, exist_ok=True)
        
        with open(os.path.join(results_dir, 'best_params.json'), 'w') as f:
            json.dump({
                'best_params': self.best_params,
                'best_score': self.best_score
            }, f, indent=2)
        
        print(f"最佳参数已保存到 models/params/best_params.json")
    
    def optimize_high_density(self):
        """针对高密度场景进行优化"""
        print("针对高密度场景优化算法参数...")
        
        # 调整参数空间，更适合高密度场景
        self.param_space = {
            'lr': [3e-4, 5e-4, 1e-3],
            'gamma': [0.99, 0.995, 0.999],
            'clip_eps': [0.15, 0.2, 0.25],
            'hidden_dim': [64, 128, 256]
        }
        
        best_params, best_score = self.grid_search()
        print(f"高密度场景最佳参数: {best_params}, 得分: {best_score:.4f}")
        
        return best_params

if __name__ == "__main__":
    optimizer = ParameterOptimizer()
    optimizer.optimize_high_density()

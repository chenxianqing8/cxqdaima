import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, clip_eps=0.2):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.clip_eps = clip_eps
        
        # 策略网络
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim * 2)  # 均值和标准差
        )
        
        # 价值网络
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 参数初始化
        for m in self.actor.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.constant_(m.bias, 0)
        
        for m in self.critic.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.constant_(m.bias, 0)
        
        self.optimizer = optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
    
    def get_action(self, state):
        state = torch.FloatTensor(state)
        mu, log_std = self.actor(state).chunk(2, dim=-1)
        # 限制标准差范围
        log_std = torch.clamp(log_std, -2, 2)
        std = log_std.exp()
        dist = Normal(mu, std)
        action = dist.sample()
        # 限制动作范围
        action = torch.clamp(action, -1, 1)
        log_prob = dist.log_prob(action).sum(-1)
        return action.numpy(), log_prob.item()
    
    def compute_returns(self, rewards, next_values, dones):
        returns = []
        R = next_values[-1]
        for i in reversed(range(len(rewards))):
            R = rewards[i] + self.gamma * R * (1 - dones[i])
            returns.insert(0, R)
        return returns
    
    def update(self, states, actions, log_probs, returns, values):
        states = torch.FloatTensor(np.array(states))
        actions = torch.FloatTensor(np.array(actions))
        log_probs = torch.FloatTensor(log_probs)
        returns = torch.FloatTensor(returns)
        values = torch.FloatTensor(values)
        
        # 计算优势函数
        advantages = returns - values
        # 确保advantages的维度正确
        if len(advantages.shape) == 0:
            advantages = advantages.unsqueeze(0)
        # 标准化优势函数
        adv_mean = advantages.mean()
        adv_std = advantages.std()
        if adv_std > 1e-8:
            advantages = (advantages - adv_mean) / adv_std
        else:
            advantages = advantages - adv_mean
        
        # 重新计算动作概率
        mu, log_std = self.actor(states).chunk(2, dim=-1)
        # 限制标准差范围
        log_std = torch.clamp(log_std, -2, 2)
        std = log_std.exp()
        dist = Normal(mu, std)
        new_log_probs = dist.log_prob(actions).sum(-1)
        
        # 计算比率
        ratio = (new_log_probs - log_probs).exp()
        
        # 计算PPO目标函数
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        
        # 计算价值函数损失
        new_values = self.critic(states).squeeze()
        # 确保维度匹配
        if len(new_values.shape) == 0:
            new_values = new_values.unsqueeze(0)
        critic_loss = nn.MSELoss()(new_values, returns)
        
        # 总损失
        loss = actor_loss + 0.5 * critic_loss
        
        # 更新网络
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), max_norm=0.5)
        self.optimizer.step()
        
        return loss.item()

class ResourceAllocationEnv:
    def __init__(self):
        # 资源总量
        self.total_bandwidth = 10  # 10Gbps
        self.total_computation = 500  # 500TOPS
        self.total_sensing_slots = 100  # 100个感知时隙
        
        # 状态空间维度
        self.state_dim = 10  # 车辆位置(2)、速度(1)、任务类型(3)、任务优先级(1)、资源剩余(3)
        # 动作空间维度
        self.action_dim = 3  # 通信带宽分配、计算资源分配、感知时隙分配
    
    def reset(self):
        # 随机初始化状态
        state = np.array([
            np.random.uniform(0, 1000),  # 车辆x位置
            np.random.uniform(0, 100),   # 车辆y位置
            np.random.uniform(0, 33.33),  # 车辆速度
            np.random.choice([1, 0, 0]),  # 任务类型：通信
            np.random.choice([0, 1, 0]),  # 任务类型：计算
            np.random.choice([0, 0, 1]),  # 任务类型：感知
            np.random.uniform(1, 5),      # 任务优先级
            self.total_bandwidth,         # 剩余带宽
            self.total_computation,        # 剩余计算资源
            self.total_sensing_slots       # 剩余感知时隙
        ])
        return state
    
    def step(self, state, action):
        # 动作归一化
        action = np.clip(action, 0, 1)
        
        # 计算资源分配
        bandwidth_allocation = action[0] * self.total_bandwidth
        computation_allocation = action[1] * self.total_computation
        sensing_allocation = action[2] * self.total_sensing_slots
        
        # 更新资源剩余
        new_bandwidth = self.total_bandwidth - bandwidth_allocation
        new_computation = self.total_computation - computation_allocation
        new_sensing = self.total_sensing_slots - sensing_allocation
        
        # 计算奖励
        # 1. 资源利用率
        resource_utilization = (bandwidth_allocation + computation_allocation/50 + sensing_allocation/10) / (self.total_bandwidth + self.total_computation/50 + self.total_sensing_slots/10)
        
        # 2. 时延
        distance = np.sqrt(state[0]**2 + state[1]**2)
        latency = distance / (3e8) + 10 / (bandwidth_allocation + 1e-8) + 100 / (computation_allocation + 1e-8)
        latency_reward = max(0, 1 - latency / 100)
        
        # 3. 感知精度
        sensing_accuracy = min(1, sensing_allocation / 10)
        
        # 4. 任务优先级
        priority = state[6]
        
        # 总奖励
        reward = 0.3 * resource_utilization + 0.3 * latency_reward + 0.3 * sensing_accuracy + 0.1 * priority
        
        # 新状态
        new_state = np.array([
            state[0] + state[2] * 0.1,  # 更新位置
            state[1],
            state[2] + np.random.normal(0, 1),  # 速度变化
            state[3],
            state[4],
            state[5],
            state[6],
            new_bandwidth,
            new_computation,
            new_sensing
        ])
        
        # 检查是否完成
        done = (new_bandwidth < 0.1) or (new_computation < 0.1) or (new_sensing < 0.1)
        
        return new_state, reward, done

if __name__ == "__main__":
    env = ResourceAllocationEnv()
    agent = PPOAgent(env.state_dim, env.action_dim)
    
    # 训练循环
    episodes = 1000
    for episode in range(episodes):
        state = env.reset()
        states = []
        actions = []
        log_probs = []
        rewards = []
        values = []
        dones = []
        
        for step in range(100):
            action, log_prob = agent.get_action(state)
            next_state, reward, done = env.step(state, action)
            
            # 计算价值
            value = agent.critic(torch.FloatTensor(state)).item()
            
            states.append(state)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            values.append(value)
            dones.append(done)
            
            state = next_state
            if done:
                break
        
        # 计算最后一个状态的价值
        last_value = agent.critic(torch.FloatTensor(state)).item()
        returns = agent.compute_returns(rewards, [last_value], dones)
        
        # 更新网络
        loss = agent.update(states, actions, log_probs, returns, values)
        
        if episode % 100 == 0:
            print(f"Episode {episode}, Loss: {loss:.4f}, Average Reward: {np.mean(rewards):.4f}")

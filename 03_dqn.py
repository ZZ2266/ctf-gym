# DQN (Deep Q-Network)：把 Q-table 换成神经网络
# Q-table 只能处理离散状态（要分桶），DQN 直接吃连续状态
# 这就是 2015 年 DeepMind 打 Atari 的算法
import gymnasium as gym            # RL 环境
import numpy as np                 # 数值计算
import torch                       # PyTorch 深度学习框架
import torch.nn as nn              # 神经网络模块（层、损失函数等）
import torch.optim as optim        # 优化器（Adam、SGD 等）
import random                      # 随机数（用于经验回放的采样）
from collections import deque      # 双端队列（用于经验回放缓冲区）

# ═══════ ① Q 网络定义 ═══════
# 替代 Q-table：输入 state(4个数) → 输出每个 action 的 Q 值(2个数)
class QNetwork(nn.Module):                         # 继承 nn.Module，这是 PyTorch 定义网络的标准方式
    def __init__(self):                            # 构造函数，定义网络有哪些层
        super().__init__()                         # 调用父类构造函数（PyTorch 要求的）
        self.net = nn.Sequential(                  # Sequential：把多层按顺序串起来
            nn.Linear(4, 64),                      # 第 1 层：4 个输入 → 64 个神经元（4 = state 维度）
            nn.ReLU(),                             # 激活函数：负数变 0，正数不变（给网络非线性能力）
            nn.Linear(64, 64),                     # 第 2 层：64 → 64
            nn.ReLU(),                             # 又一个激活函数
            nn.Linear(64, 2),                      # 输出层：64 → 2（2 = action 数量，每个 action 一个 Q 值）
        )                                          # 整个网络：4 → 64 → 64 → 2

    def forward(self, x):                          # 前向传播：输入 state，输出 Q 值
        return self.net(x)                         # 数据依次流过 Sequential 里的每一层


# ═══════ ② 经验回放缓冲区 ═══════
# DQN 的关键技巧之一：不是每走一步就立刻学，而是把经历存起来，随机抽样学
# 为什么？因为连续的 step 之间高度相关（s1→s2→s3），直接学会让网络震荡
# 随机抽样打破了时间相关性，训练更稳定
class ReplayBuffer:
    def __init__(self, capacity):                  # capacity：缓冲区最多存多少条经验
        self.buffer = deque(maxlen=capacity)        # deque 满了会自动丢弃最旧的

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))  # 存一条经验

    def sample(self, batch_size):                  # 随机抽 batch_size 条经验
        batch = random.sample(self.buffer, batch_size)                 # 从缓冲区里随机抽
        states, actions, rewards, next_states, dones = zip(*batch)     # 拆成 5 个元组
        return (np.array(states), np.array(actions), np.array(rewards, dtype=np.float32),
                np.array(next_states), np.array(dones, dtype=np.float32))

    def __len__(self):                             # 当前缓冲区里有多少条
        return len(self.buffer)


# ═══════ ③ 超参数 ═══════
EPISODES      = 500                # 训练多少个 episode（DQN 比 Q-learning 学得快，不需要 5000）
BATCH_SIZE    = 64                 # 每次从缓冲区抽多少条经验来训练
GAMMA         = 0.99               # 折扣因子 γ（跟 Q-learning 一样的意义）
LR            = 1e-3               # 神经网络学习率（Adam 优化器的步长）
EPSILON_START = 1.0                # 初始探索率
EPSILON_END   = 0.01               # 最终探索率
EPSILON_DECAY = 0.995              # 每个 episode 后 epsilon *= EPSILON_DECAY（指数衰减）
BUFFER_SIZE   = 10000              # 经验缓冲区大小
TARGET_UPDATE = 10                 # 每多少个 episode 更新一次 target 网络

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 有 GPU 用 GPU

# ═══════ ④ 初始化 ═══════
env = gym.make("CartPole-v1")                      # 环境
q_net = QNetwork().to(DEVICE)                      # 在线网络（正在训练的）
target_net = QNetwork().to(DEVICE)                 # 目标网络（冻住的，用于算 target Q 值）
target_net.load_state_dict(q_net.state_dict())     # 初始时两个网络权重一样
# 为什么要两个网络？
# 如果只用一个网络，更新 Q(s,a) 的同时 max Q(s',a') 也在变 → 追自己的尾巴 → 训练不稳定
# target_net 每隔几个 episode 才从 q_net 复制一次，提供稳定的学习目标

optimizer = optim.Adam(q_net.parameters(), lr=LR)  # Adam 优化器，只优化 q_net
buffer = ReplayBuffer(BUFFER_SIZE)                 # 经验缓冲区
epsilon = EPSILON_START                            # 当前探索率

print("=" * 60)
print(f"DQN 训练  |  设备: {DEVICE}  |  网络参数量: {sum(p.numel() for p in q_net.parameters())}")
print("=" * 60)

# ═══════ ⑤ 训练循环 ═══════
reward_history = []                                # 记录每个 episode 的 reward

for ep in range(EPISODES):
    state, _ = env.reset()                         # 开一局
    total_reward = 0                               # 累计 reward

    while True:
        # ε-greedy 选动作
        if random.random() < epsilon:
            action = env.action_space.sample()                          # 探索
        else:
            with torch.no_grad():                                       # 不算梯度（推理模式）
                s_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)  # state → tensor
                q_values = q_net(s_tensor)                               # 前向传播得 Q 值
                action = q_values.argmax(dim=1).item()                   # 选 Q 值最大的动作

        # 执行动作
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated                                   # 统一成一个 flag

        # 存入经验缓冲区
        buffer.push(state, action, reward, next_state, done)

        total_reward += reward
        state = next_state

        # 缓冲区够大了才开始训练（攒够一个 batch 的经验）
        if len(buffer) >= BATCH_SIZE:
            # 从缓冲区随机抽一批经验
            states, actions, rewards, next_states, dones = buffer.sample(BATCH_SIZE)

            # 转成 PyTorch tensor
            states_t      = torch.FloatTensor(states).to(DEVICE)          # (64, 4)
            actions_t     = torch.LongTensor(actions).to(DEVICE)          # (64,)
            rewards_t     = torch.FloatTensor(rewards).to(DEVICE)         # (64,)
            next_states_t = torch.FloatTensor(next_states).to(DEVICE)     # (64, 4)
            dones_t       = torch.FloatTensor(dones).to(DEVICE)           # (64,)

            # 计算当前 Q 值：q_net 对 states 输出 Q 值，取实际执行的 action 对应的那个
            current_q = q_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
            # gather(1, actions_t)：在 dim=1（action 维）按 actions_t 的索引取值
            # 结果：每条经验对应的 Q(s, a_actual)

            # 计算 target Q 值：用 target_net（冻住的）算下一步的最大 Q
            with torch.no_grad():                                         # target 不需要梯度
                next_q = target_net(next_states_t).max(dim=1).values      # max Q(s', a')
                target_q = rewards_t + GAMMA * next_q * (1 - dones_t)     # r + γ * max Q(s',a')
                # (1 - dones_t)：如果 done=True，未来 Q=0（没有下一步了）

            # 计算 loss 并更新 q_net
            loss = nn.MSELoss()(current_q, target_q)                      # 均方误差
            optimizer.zero_grad()                                          # 清除上一步的梯度
            loss.backward()                                                # 反向传播算梯度
            optimizer.step()                                               # 更新权重

        if done:
            break

    # 衰减探索率
    epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

    # 定期把 q_net 的权重复制给 target_net
    if (ep + 1) % TARGET_UPDATE == 0:
        target_net.load_state_dict(q_net.state_dict())

    reward_history.append(total_reward)

    # 每 50 个 episode 打印一次
    if (ep + 1) % 50 == 0:
        avg = np.mean(reward_history[-50:])
        print(f"  Episode {ep+1:4d}  avg_reward(50)={avg:6.1f}  epsilon={epsilon:.3f}")

# ═══════ ⑥ 测试 ═══════
print("\n" + "=" * 60)
print("训练完成，测试 10 局")
print("=" * 60)

test_rewards = []
for ep in range(10):
    state, _ = env.reset()
    total_reward = 0
    while True:
        with torch.no_grad():
            s_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            action = q_net(s_tensor).argmax(dim=1).item()              # 纯利用
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    test_rewards.append(total_reward)
    print(f"  测试第 {ep+1} 局: reward = {total_reward}")

print(f"\n  测试平均 reward = {np.mean(test_rewards):.1f}")
print(f"  对比: 随机~20  手写规则~60  Q-table~192  DQN→?")

env.close()

# ═══════ 总结 ═══════
print("\n" + "=" * 60)
print("DQN vs Q-learning:")
print("  Q-learning: 状态必须离散化 → 精度有限 → CartPole 约 192 分")
print("  DQN: 神经网络直接处理连续状态 → 更精确 → 应该接近 500 分")
print()
print("DQN 三个关键技巧:")
print("  1. 经验回放: 存经验→随机抽样训练，打破时间相关性")
print("  2. Target 网络: 冻住一个网络算目标值，防止训练震荡")
print("  3. ε-greedy: 探索与利用的平衡")
print()
print("DQN 的局限: 只能处理离散动作（选 0 或 1）")
print("连续动作（比如'推力大小 0~10N'）需要 PPO/SAC 等算法")
print("=" * 60)

# PPO (Proximal Policy Optimization)：当前最主流的 RL 算法
# DQN 学的是 Q 值（间接推出策略），PPO 直接学策略本身
# RLHF 里用的就是 PPO——LLM 就是 policy 网络，token 概率就是动作概率
import gymnasium as gym            # RL 环境
import numpy as np                 # 数值计算
import torch                       # PyTorch
import torch.nn as nn              # 神经网络模块
import torch.optim as optim        # 优化器

# ═══════ ① Actor-Critic 网络 ═══════
# PPO 用两个"头"：
#   Actor（演员）：输出动作概率 → "我觉得该选哪个动作"
#   Critic（评委）：输出状态价值 → "我觉得当前状态值多少分"
# 底层共享参数（两个头看到的信息一样，但输出不同的东西）
class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(               # 共享的特征提取层
            nn.Linear(4, 64),                      # state(4) → 64
            nn.Tanh(),                             # 激活函数（PPO 常用 Tanh 而不是 ReLU）
            nn.Linear(64, 64),                     # 64 → 64
            nn.Tanh(),
        )
        self.actor = nn.Linear(64, 2)              # Actor 头：64 → 2（每个动作一个 logit）
        self.critic = nn.Linear(64, 1)             # Critic 头：64 → 1（状态价值，一个数）

    def forward(self, x):
        features = self.shared(x)                  # 共享层提取特征
        logits = self.actor(features)              # Actor 输出动作 logits（未归一化的分数）
        value = self.critic(features)              # Critic 输出状态价值
        return logits, value

    def get_action(self, state):
        """给一个 state，采样一个动作，返回动作、log 概率、状态价值"""
        logits, value = self.forward(state)                             # 前向传播
        probs = torch.softmax(logits, dim=-1)                          # logits → 概率分布
        dist = torch.distributions.Categorical(probs)                  # 构建分类分布
        action = dist.sample()                                         # 按概率随机采样一个动作
        log_prob = dist.log_prob(action)                               # 该动作的 log 概率
        return action.item(), log_prob, value.squeeze()

    def evaluate(self, states, actions):
        """给一批 state 和 action，算 log 概率、状态价值、熵"""
        logits, values = self.forward(states)                          # 批量前向传播
        probs = torch.softmax(logits, dim=-1)                         # 批量算概率
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)                             # 批量算 log 概率
        entropy = dist.entropy()                                       # 策略的熵（越大越随机）
        return log_probs, values.squeeze(), entropy


# ═══════ ② 超参数 ═══════
EPISODES       = 1000              # 训练多少个 episode（加到 1000）
GAMMA          = 0.99              # 折扣因子
GAE_LAMBDA     = 0.95              # GAE 参数（优势函数的平滑系数）
PPO_EPOCHS     = 4                 # 每收集一批数据后，用这批数据训练几轮
CLIP_EPSILON   = 0.2              # PPO 的核心：裁剪比率，限制策略更新幅度
LR             = 3e-4              # 学习率
ENTROPY_COEF   = 0.01              # 熵奖励系数（鼓励探索）
VALUE_COEF     = 0.5               # Critic loss 的权重
UPDATE_EVERY   = 256               # 每收集多少步经验后做一次 PPO 更新（256 步更新一次，更频繁）
MINI_BATCH     = 64                # PPO 更新时的 mini-batch 大小

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ═══════ ③ 初始化 ═══════
env = gym.make("CartPole-v1")
model = ActorCritic().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)

print("=" * 60)
print(f"PPO 训练  |  设备: {DEVICE}  |  参数量: {sum(p.numel() for p in model.parameters())}")
print("=" * 60)


# ═══════ ④ GAE（广义优势估计）═══════
# 优势 A(s,a) = "在 s 做 a 比平均水平好多少"
# A > 0：这个动作比平均好 → 增大它的概率
# A < 0：这个动作比平均差 → 减小它的概率
# GAE 用指数加权平均来平衡偏差和方差
def compute_gae(rewards, values, dones, next_value):
    advantages = []                                    # 存放每一步的优势
    gae = 0                                            # 累计的 GAE 值
    values = values + [next_value]                     # 在末尾加上最后一个状态的价值
    for t in reversed(range(len(rewards))):            # 从后往前算（未来的信息往前传）
        delta = rewards[t] + GAMMA * values[t+1] * (1 - dones[t]) - values[t]
        # delta = TD 误差 = 实际 reward + 折扣后的下一步价值 - 当前价值估计
        gae = delta + GAMMA * GAE_LAMBDA * (1 - dones[t]) * gae
        # GAE = 当前 TD 误差 + 衰减的未来 GAE（指数加权平均）
        advantages.insert(0, gae)                      # 插到列表头部（因为是倒着算的）
    returns = [adv + val for adv, val in zip(advantages, values[:-1])]
    # returns = advantages + values = 目标价值（Critic 要学的目标）
    return advantages, returns


# ═══════ ⑤ 训练循环 ═══════
print("\n开始训练...")
reward_history = []
global_step = 0

# 收集经验的缓冲区（每次收集 UPDATE_EVERY 步后做一次 PPO 更新）
buf_states, buf_actions, buf_log_probs, buf_rewards, buf_dones, buf_values = [], [], [], [], [], []

state, _ = env.reset()
ep_reward = 0
ep_count = 0

while ep_count < EPISODES:
    # 收集一步经验
    s_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)        # state → tensor
    action, log_prob, value = model.get_action(s_tensor)               # 按策略采样动作

    next_state, reward, terminated, truncated, _ = env.step(action)    # 执行动作
    done = terminated or truncated

    # 存入缓冲区
    buf_states.append(state)
    buf_actions.append(action)
    buf_log_probs.append(log_prob.item())
    buf_rewards.append(reward)
    buf_dones.append(float(done))
    buf_values.append(value.item())

    ep_reward += reward
    global_step += 1
    state = next_state

    if done:
        reward_history.append(ep_reward)
        ep_count += 1
        if ep_count % 50 == 0:
            avg = np.mean(reward_history[-50:])
            print(f"  Episode {ep_count:4d}  avg_reward(50)={avg:6.1f}  steps={global_step}")
        ep_reward = 0
        state, _ = env.reset()

    # 收集够了，做一次 PPO 更新
    if global_step % UPDATE_EVERY == 0 and len(buf_states) > 0:
        # 算最后一个状态的价值（用于 GAE 计算）
        with torch.no_grad():
            last_s = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            _, last_val = model(last_s)
            last_val = last_val.item()

        # 计算 GAE 和 returns
        advantages, returns = compute_gae(buf_rewards, buf_values, buf_dones, last_val)

        # 转成 tensor
        states_t     = torch.FloatTensor(np.array(buf_states)).to(DEVICE)
        actions_t    = torch.LongTensor(buf_actions).to(DEVICE)
        old_logprobs = torch.FloatTensor(buf_log_probs).to(DEVICE)
        advantages_t = torch.FloatTensor(advantages).to(DEVICE)
        returns_t    = torch.FloatTensor(returns).to(DEVICE)

        # 标准化优势（减均值除标准差，训练更稳定）
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # PPO 核心：用这批数据训练 PPO_EPOCHS 轮
        n_samples = len(buf_states)
        for _ in range(PPO_EPOCHS):
            # 随机打乱，分 mini-batch
            indices = np.random.permutation(n_samples)
            for start in range(0, n_samples, MINI_BATCH):
                end = start + MINI_BATCH
                idx = indices[start:end]

                # 取出这个 mini-batch
                mb_states   = states_t[idx]
                mb_actions  = actions_t[idx]
                mb_old_lp   = old_logprobs[idx]
                mb_advs     = advantages_t[idx]
                mb_returns  = returns_t[idx]

                # 用当前网络重新算 log 概率和价值
                new_log_probs, new_values, entropy = model.evaluate(mb_states, mb_actions)

                # ═══════ PPO 的灵魂：裁剪目标函数 ═══════
                # ratio = π_new(a|s) / π_old(a|s)  新旧策略的概率比
                ratio = torch.exp(new_log_probs - mb_old_lp)

                # 未裁剪的目标：ratio × advantage
                surr1 = ratio * mb_advs

                # 裁剪后的目标：把 ratio 限制在 [1-ε, 1+ε] 范围内
                surr2 = torch.clamp(ratio, 1 - CLIP_EPSILON, 1 + CLIP_EPSILON) * mb_advs

                # 取两者的较小值 → 保守更新，防止策略变化太大
                # 这就是 PPO 的名字来源："Proximal" = 近端 = 不要走太远
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic loss：价值网络的预测和实际 return 的差距
                critic_loss = nn.MSELoss()(new_values, mb_returns)

                # 熵奖励：鼓励策略保持一定随机性，防止过早收敛
                entropy_loss = -entropy.mean()

                # 总 loss
                loss = actor_loss + VALUE_COEF * critic_loss + ENTROPY_COEF * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)      # 梯度裁剪防爆炸
                optimizer.step()

        # 清空缓冲区
        buf_states, buf_actions, buf_log_probs = [], [], []
        buf_rewards, buf_dones, buf_values = [], [], []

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
            logits, _ = model(s_tensor)
            action = logits.argmax(dim=-1).item()                      # 测试时选概率最大的
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    test_rewards.append(total_reward)
    print(f"  测试第 {ep+1} 局: reward = {total_reward}")

print(f"\n  测试平均 reward = {np.mean(test_rewards):.1f}")
print(f"  对比: 随机~20  手写~60  Q-table~192  DQN=500  PPO→?")

env.close()

# ═══════ 总结 ═══════
print("\n" + "=" * 60)
print("PPO 要点:")
print("  1. Actor-Critic: Actor 输出动作概率，Critic 评估状态价值")
print("  2. 优势函数 A(s,a): 这个动作比平均好多少 → 好就加大概率，差就减小")
print("  3. 裁剪: ratio 被限制在 [0.8, 1.2]，防止策略一步跳太远")
print("  4. 熵奖励: 鼓励探索，防止策略过早坍缩到一个动作")
print()
print("PPO 在 RLHF 里的角色:")
print("  Actor = LLM（输出 token 概率）")
print("  Critic = Reward Model（评估回答质量）")
print("  Advantage = 这个回答比平均水平好多少")
print("  Clip = 防止 LLM 更新太猛，忘掉原来学的东西")
print("=" * 60)

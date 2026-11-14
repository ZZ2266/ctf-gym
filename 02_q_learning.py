# Q-Learning：最经典的 RL 算法，用一张表格学出"每个状态下该选什么动作"
# 不用神经网络，纯查表——理解了这个，DQN 就是把表格换成神经网络
import gymnasium as gym            # RL 环境库
import numpy as np                 # 数值计算库（操作数组/矩阵）

# ═══════ ① 创建环境 ═══════
env = gym.make("CartPole-v1")      # 竖杆子环境，跟 01 一样

# ═══════ ② 把连续状态离散化 ═══════
# CartPole 的 state 是 4 个连续浮点数：[车位置, 车速度, 杆角度, 杆角速度]
# Q-table 是一张表，key 必须是离散的，不能用浮点数当 key
# 所以要把连续值"分桶"——比如角度 -0.05~0.05 归为桶 3，0.05~0.15 归为桶 4...
#
# 每个维度分 N_BINS 个桶，4 个维度就有 N_BINS^4 种状态组合

N_BINS = 12                        # 每个维度分 12 个桶（总共 12^4 = 20736 种状态）

# 每个维度的分桶边界
# 前两个维度（车位置和速度）范围大但不重要，粗分
# 后两个维度（杆角度和角速度）是关键，细分
BINS = [
    np.linspace(-2.4, 2.4, N_BINS - 1),     # 车位置：-2.4 到 2.4 之间均匀切 11 刀 → 12 个桶
    np.linspace(-2.0, 2.0, N_BINS - 1),      # 车速度：范围截断到 ±2（原始可以到 ±inf）
    np.linspace(-0.42, 0.42, N_BINS - 1),    # 杆角度：±0.42 弧度（±24°），超过就倒了
    np.linspace(-3.5, 3.5, N_BINS - 1),      # 杆角速度：范围截断到 ±3.5
]


def discretize(state):
    """把连续 state 转成离散桶编号的元组，用于 Q-table 的 key"""
    discrete = []                              # 存放每个维度的桶编号
    for i in range(4):                         # 遍历 state 的 4 个维度
        idx = np.digitize(state[i], BINS[i])   # digitize：找 state[i] 落在第几个桶里
        discrete.append(idx)                   # 把桶编号加到列表里
    return tuple(discrete)                     # 转成元组（列表不能当字典 key，元组可以）


# ═══════ ③ 初始化 Q-table ═══════
# Q-table[state][action] = "在 state 下选 action，预期未来能拿多少总 reward"
# 初始全填 0——agent 一开始什么都不知道
q_table = np.zeros([N_BINS] * 4 + [2])        # 形状: (12,12,12,12,2)，最后一维是 2 个 action
# [N_BINS]*4 = [12,12,12,12]，加上 [2] = [12,12,12,12,2]
# 总共 12^4 × 2 = 41472 个格子

print("=" * 60)
print("Q-table 形状:", q_table.shape)
print(f"总共 {q_table.size} 个格子，每个格子存一个 Q 值")
print("=" * 60)

# ═══════ ④ Q-learning 超参数 ═══════
EPISODES      = 5000               # 训练多少个 episode（轨迹）
LEARNING_RATE = 0.1                # α：学习率，每次更新 Q 值时走多大步
DISCOUNT      = 0.99               # γ：折扣因子，未来 reward 的权重（0.99 = 很看重未来）
EPSILON_START = 1.0                # 初始探索率：100% 随机（一开始完全不知道该怎么做）
EPSILON_END   = 0.01               # 最终探索率：1% 随机（学完后偶尔探索一下）
EPSILON_DECAY = EPSILON_START / (EPISODES * 0.8)  # 线性衰减，80% 的 episode 内从 1.0 降到接近 0

epsilon = EPSILON_START             # 当前探索率

# ═══════ ⑤ Q-learning 核心公式 ═══════
# Q(s,a) ← Q(s,a) + α × [r + γ × max_a' Q(s',a') - Q(s,a)]
#
# 翻译成人话：
#   旧估计 = Q(s,a)                         当前认为"在 s 做 a 能拿多少分"
#   实际体验 = r + γ × max Q(s',a')         这一步实际拿了 r，加上下一步最好能拿多少
#   误差 = 实际体验 - 旧估计                 差了多少
#   更新 = 旧估计 + α × 误差                 往实际体验的方向走一小步
#
# 反复更新，Q-table 会越来越准，最终收敛到真实值

# ═══════ ⑥ 训练循环 ═══════
print("\n开始训练...")

reward_history = []                # 记录每个 episode 的总 reward，用于观察学习曲线

for ep in range(EPISODES):
    state, _ = env.reset()         # 开一局新的
    s = discretize(state)          # 连续 state → 离散桶编号
    total_reward = 0               # 这局的累计 reward

    while True:
        # ε-greedy 策略：以 ε 概率随机探索，以 1-ε 概率选 Q 值最大的动作
        if np.random.random() < epsilon:
            action = env.action_space.sample()         # 探索：随机选
        else:
            action = np.argmax(q_table[s])             # 利用：选 Q 值最大的动作

        # 执行动作
        next_state, reward, terminated, truncated, _ = env.step(action)
        s_next = discretize(next_state)                # 新状态也要离散化

        # Q-learning 更新
        old_q = q_table[s][action]                     # 旧的 Q 估计
        if terminated:
            target = reward                            # 如果 episode 结束了，没有"未来"
        else:
            target = reward + DISCOUNT * np.max(q_table[s_next])  # r + γ × max Q(s',a')
        q_table[s][action] = old_q + LEARNING_RATE * (target - old_q)  # 更新公式

        total_reward += reward
        s = s_next                                     # 移动到新状态

        if terminated or truncated:
            break

    # 衰减探索率
    epsilon = max(EPSILON_END, epsilon - EPSILON_DECAY)

    reward_history.append(total_reward)

    # 每 500 个 episode 打印一次进度
    if (ep + 1) % 500 == 0:
        avg = np.mean(reward_history[-100:])           # 最近 100 局的平均 reward
        print(f"  Episode {ep+1:5d}  avg_reward(100)={avg:6.1f}  epsilon={epsilon:.3f}")

# ═══════ ⑦ 测试训练好的 Q-table ═══════
print("\n" + "=" * 60)
print("训练完成，测试 10 局（不探索，纯利用 Q-table）")
print("=" * 60)

test_rewards = []
for ep in range(10):
    state, _ = env.reset()
    s = discretize(state)
    total_reward = 0

    while True:
        action = np.argmax(q_table[s])                 # 纯利用，不探索
        state, reward, terminated, truncated, _ = env.step(action)
        s = discretize(state)
        total_reward += reward
        if terminated or truncated:
            break

    test_rewards.append(total_reward)
    print(f"  测试第 {ep+1} 局: reward = {total_reward}")

print(f"\n  测试平均 reward = {np.mean(test_rewards):.1f}")
print(f"  （满分 500，随机策略约 20，手写规则约 60）")

env.close()

# ═══════ 总结 ═══════
print("\n" + "=" * 60)
print("Q-learning 要点:")
print("  1. Q-table[state][action] = 在 state 做 action 的未来预期总分")
print("  2. 更新公式: Q(s,a) += α × [r + γ × max Q(s',a') - Q(s,a)]")
print("     α=学习率  γ=折扣因子  r=当前reward  s'=下一状态")
print("  3. ε-greedy: 早期多探索(随机)，后期多利用(选最优)")
print("  4. 局限: 状态必须离散化 → 连续/高维状态用不了表格")
print("     解决: 把表格换成神经网络 → DQN（下一个脚本）")
print("=" * 60)

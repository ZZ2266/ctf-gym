# 练习 gymnasium 的 reset()/step() 接口，不涉及任何安全内容
# 目的：把 state/action/reward 这套循环写成手感，后面搭安全环境时直接复用这套接口
import gymnasium as gym           # 导入gymnasium库，取别名gym，以后用gym.xxx访问库里的东西
import random                     # 导入random库（这个脚本其实没直接用到，先留着）

env = gym.make("CartPole-v1")     # 调用gym库里的make函数，生产一个CartPole环境对象，存进变量env
# CartPole：一根杆子立在小车上，action=左推/右推，活得越久reward越高，杆倒了就结束

# ═══════ ① 看一下这个环境的 state/action 长什么样 ═══════
print("=" * 74)                   # 打印74个等号，当分隔线用
print("① 环境的基本信息")          # 打印一行标题文字
print("=" * 74)                   # 再打印一次分隔线

print(f"  动作空间(action space): {env.action_space}")
# f-string：把env对象里的action_space属性的值，嵌进字符串里打印出来
# action_space是env自带的一个数据，描述"合法动作有哪些"，这里是Discrete(2)=只能选0或1

print(f"  状态空间(observation space): {env.observation_space}")
# 同理，打印env.observation_space——描述"合法状态长什么样"，这里是4个连续浮点数

# ═══════ ② 跑一条完整轨迹（随机动作），把每一步打出来 ═══════
print("\n" + "=" * 74)            # \n是换行符，先换一行再打印分隔线，隔开上一段输出
print("② 跑一条轨迹：reset() 开始，每步 step(随机动作)，直到结束")
print("=" * 74)

state, info = env.reset(seed=42)
# 调用env的reset方法，重新开始一条新轨迹，返回(初始状态, 额外信息)这个元组
# seed=42固定随机数种子，保证每次运行这行代码，杆子的初始角度都一样（方便复现）
# 用逗号分隔两个变量名，Python会自动把返回的元组拆开分别赋值

print(f"  state0 = {state}")      # 打印刚拿到的初始状态（4个数字组成的数组）

total_reward = 0                  # 新建一个变量，初始值0，用来累加这条轨迹总共拿到的reward

for t in range(50):
    # for循环，t依次取0,1,2,...,49，最多循环50次（如果中途episode结束会提前break跳出）

    action = env.action_space.sample()
    # 调用action_space这个对象自带的sample方法，随机抽一个合法动作（这里就是随机抽0或1）

    next_state, reward, terminated, truncated, info = env.step(action)
    # 调用env的step方法，把刚抽到的action喂给它，执行一步模拟
    # 返回5个值：新状态、这一步的reward、是否"真失败"结束、是否"被迫"结束、额外信息
    # 用逗号分隔5个变量名，自动把返回的5元组拆开分别赋值

    total_reward += reward
    # 把这一步拿到的reward，加到total_reward这个累加器上（+=意思是"自己加上后面这个值"）

    print(f"  action{t}={action}  →  reward{t}={reward}  "
          f"state{t+1}={[round(x,2) for x in next_state]}  "
          f"{'【杆倒了，episode结束】' if terminated else ''}")
    # 打印这一步的详细信息，三个f-string拼在一起（Python里挨着写的字符串会自动连接成一个）
    # [round(x,2) for x in next_state]：列表推导式，把next_state里每个数字四舍五入到2位小数
    # {'...' if terminated else ''}：三元表达式，terminated为True才显示"杆倒了"这几个字，否则显示空

    state = next_state
    # 把这一步算出的新状态，存进state变量里，准备给下一轮循环当"当前状态"用（这里其实没再用到state）

    if terminated or truncated:
        # 如果"真的倒了"或者"被迫停止"，这两个条件只要有一个是True
        break
        # 就立刻跳出for循环，不再继续往后走

print(f"\n  这条轨迹总共走了 {t+1} 步，累计reward = {total_reward}")
# 打印这条轨迹的总结：t+1是因为t从0开始计数，实际走了的步数要+1；total_reward是刚才累加的总分

# ═══════ ③ 跑5条轨迹，看看"随机乱走"能撑多久——体会轨迹的随机性 ═══════
print("\n" + "=" * 74)
print("③ 跑5条独立轨迹（全随机动作），对比每条能撑多少步")
print("=" * 74)

for ep in range(5):
    # 外层循环，ep依次取0,1,2,3,4，总共跑5条独立的轨迹

    state, info = env.reset()
    # 每条新轨迹开始前，都要重新reset一次（这次没传seed，所以每条轨迹的初始状态会不一样）

    steps = 0
    # 这条轨迹目前走了几步，初始为0

    ep_reward = 0
    # 这条轨迹目前累计的reward，初始为0

    while True:
        # 无限循环，没有步数上限，靠下面的break来决定什么时候停

        action = env.action_space.sample()
        # 同上，随机抽一个合法动作

        state, reward, terminated, truncated, info = env.step(action)
        # 执行这个动作，拿到新状态、这一步reward、以及两个结束标志

        ep_reward += reward
        # 累加这一步的reward到ep_reward上

        steps += 1
        # 步数计数器+1

        if terminated or truncated:
            # 判断这条轨迹是不是该结束了
            break
            # 结束就跳出while循环

    print(f"  轨迹{ep+1}: 撑了{steps}步，reward={ep_reward}")
    # 这条轨迹跑完了，打印它总共撑了多少步、拿了多少总reward

# ═══════ ④ 手写策略：不再随机选动作，按规则算动作 ═══════
print("\n" + "=" * 74)
print("④ 跑5条轨迹，用手写策略替代随机动作，对比能撑多久")
print("=" * 74)


def heuristic_policy(state):
    # 这是一个函数，输入state，输出一个动作——这就是最朴素版本的"policy"
    angle = state[2]
    # state[2]是杆子角度（之前①打印的observation_space第3个数）
    # 角度>0表示杆子正往右倒，<0表示正往左倒
    return 1 if angle > 0 else 0
    # 规则：往右倒就推右(action=1)，往左倒就推左(action=0)，顺着倒的方向推，把杆子"接住"


for ep in range(5):
    # 同③一样，跑5条独立轨迹，方便和③的随机结果对比

    state, info = env.reset()
    # 开一局新的，拿到初始state

    steps = 0
    ep_reward = 0

    while True:
        action = heuristic_policy(state)
        # 区别就在这一行：③里是env.action_space.sample()随机抽，这里换成heuristic_policy(state)算出来

        state, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        steps += 1

        if terminated or truncated:
            break

    print(f"  轨迹{ep+1}: 撑了{steps}步，reward={ep_reward}")

env.close()
# 全部跑完，①②③④都用的同一个env对象，现在才真正释放资源

print("\n" + "=" * 74)
print("读:")
print("  state: 4个数字(小车位置/速度/杆角度/角速度)，这就是agent能看到的全部信息")
print("  action: 0或1，离散的2个选项（跟LLM agent的'自由文本动作'不同，这里动作空间很小）")
print("  reward: 每活一步给1分，杆倒了(terminated=True)episode结束")
print("  ③的5条轨迹步数不同，纯粹是随机动作的运气——这就是我们之前讲的")
print("  '同一个任务采样多条轨迹，有的轨迹撑得久(reward高)，有的撑得短(reward低)'")
print("  训练要做的事：让policy学会'该往哪边推'，而不是像这里一样瞎选")
print("  ④就是最朴素的'policy'：一个把state映射成action的规则(函数)")
print("  对比③(随机)和④(手写规则)的步数，能明显看出④撑得更久——这就是'好policy vs 瞎选'的差距")
print("  RL训练要做的事，就是把这种规则从'人手写'变成'神经网络自己学出来'")
# 这一整段都是最后打印的总结文字，跟程序逻辑无关，纯粹是读给你的结论

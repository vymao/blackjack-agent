from collections import defaultdict
import gymnasium as gym
import numpy as np
from tqdm import tqdm

from agents.vanilla_agent import BlackjackAgent
from visualize_results import plot_all_results

LEARNING_RATE = 0.01
EPISODES_TRAIN = 100000
EPISODES_TEST = 1000
START_EPSILON = 1.0
EPSILON_DECAY = START_EPSILON / (EPISODES_TRAIN / 2)
FINAL_EPSILON = 0.1

main_env = gym.make("Blackjack-v1", sab=False)
main_env = gym.wrappers.RecordEpisodeStatistics(main_env, buffer_length=EPISODES_TRAIN)


def train(agent, env, train_episodes):
    for episode in tqdm(range(train_episodes)):
        state, info = env.reset()
        done = False

        while not done:
            action = agent.get_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)

            agent.update(state, action, reward, next_state, terminated)

            done = terminated or truncated
            state = next_state

        agent.decay_epsilon()


def test(agent, env, test_episodes):
    total_rewards = []

    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for _ in range(test_episodes):
        state, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.get_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)

            state = next_state
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    agent.epsilon = old_epsilon
    win_rate = np.mean(np.array(total_rewards) > 0)
    avg_reward = np.mean(total_rewards)

    print(f"Test Results over {test_episodes} episodes:")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Average Reward: {avg_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")


agent = BlackjackAgent(
    main_env,
    learning_rate=LEARNING_RATE,
    initial_epsilon=START_EPSILON,
    final_epsilon=FINAL_EPSILON,
    epsilon_decay=EPSILON_DECAY,
)

train(agent, main_env, EPISODES_TRAIN)
plot_all_results(main_env, agent)
test(agent, main_env, EPISODES_TEST)

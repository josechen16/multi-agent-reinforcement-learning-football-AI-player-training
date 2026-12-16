# Multi-Agent Reinforcement Learning for Tactical Adaptation in Football

Learning adaptive passing and pressing strategies in 3v3 football using Multi-Agent Proximal Policy Optimization (MAPPO), opponent-history augmentation, and reward shaping.

**Author:** I-Chuan Chen  
**Institution:** Johns Hopkins University  
**Project:** Multi-Agent Systems, Fall 2026

## Research Question

Can incorporating recent opponent behavior history into MAPPO improve tactical adaptation when an opposing team changes its defensive strategy during a football match, without online policy updates?

This project also investigates how reward design influences the effectiveness of opponent-history augmentation.

## Project Highlights

- Custom 3v3 Google Research Football environment
- MAPPO implemented in PyTorch
- Centralized Training with Decentralized Execution (CTDE)
- Shared actor and centralized critic
- Opponent-history feature engineering
- Dynamic rule-based opponent strategies
- Two reward-shaping mechanisms
- 2 x 2 factorial experimental design
- 2 million formal training steps
- 800 main evaluation matches
- Paired bootstrap confidence intervals
- Paired sign-flip tests and Holm correction
- Event-aligned tactical adaptation analysis
- Docker-based ARM64 development environment

## System Architecture

```mermaid
flowchart TD
    A[Google Research Football] --> B[Observation Encoder]
    A --> C[Opponent History Encoder]
    B --> D[Shared Actor Network]
    C --> D
    B --> E[Centralized Critic]
    D --> F[Three Agent Actions]
    F --> A
    A --> G[Reward Function]
    G --> H[Rollout Buffer]
    E --> H
    H --> I[Generalized Advantage Estimation]
    I --> J[PPO Optimization]
    J --> D
    J --> E
```

## Football Environment

The environment contains three controlled outfield players
and one built-in goalkeeper per team.

| Component | Configuration |
|---|---|
| Environment | Google Research Football |
| Controlled learning agents | 3 |
| Opponent agents | 3 |
| Action space | 19 discrete actions per agent |
| Baseline observation | 86 features |
| History observation | 186 features |
| Centralized critic state | 258 features |
| Episode length | 1,001 steps |

Available actions include movement, passing, shooting,
sprinting, dribbling, and sliding.

## Opponent Strategies

Two rule-based defensive strategies are implemented:

### High Pressing

Opponents aggressively approach the ball and attempt
to reduce the available space for the attacking team.

### Compact Defense

Opponents maintain a deeper defensive line and assigned
defensive positions, with the nearest defender challenging
the ball under specified conditions.

Four evaluation scenarios are considered:

| Scenario | Opponent behavior |
|---|---|
| High Pressing | Stationary high pressing |
| Compact Defense | Stationary compact defense |
| Random Switch | High pressing to compact defense |
| Reverse Switch | Compact defense to high pressing |

The forward switch occurs randomly between steps 300 and 700.
The reverse switch occurs at step 500.

The learning agents are not explicitly informed of the
opponent's strategy or switching time.

## MAPPO Algorithm

The implementation uses a shared actor network and a
centralized critic.

| Network | Architecture |
|---|---|
| Baseline Actor | 86 -> 128 -> 128 -> 19 |
| History Actor | 186 -> 128 -> 128 -> 19 |
| Centralized Critic | 258 -> 128 -> 128 -> 1 |

The actor produces action logits, while the critic estimates
the expected discounted team return.

The training pipeline includes:

1. Multi-agent rollout collection
2. Centralized value estimation
3. Temporal-difference residual calculation
4. Generalized Advantage Estimation (GAE)
5. PPO clipped policy optimization
6. Value function optimization
7. Entropy regularization
8. Gradient clipping and Adam optimization

## Opponent-History Augmentation

The proposed extension provides each agent with recent
opponent behavior information.

Ten features are extracted at each time step:

| Feature | Dimensions |
|---|---:|
| Opponent distances to the ball | 3 |
| Opponent movement speeds | 3 |
| Defensive line position | 1 |
| Team spread | 1 |
| Nearest opponent distance to the ball | 1 |
| Opponent possession indicator | 1 |
| Total | 10 |

A history window of 10 time steps produces 100 additional
features.

Baseline observation: 86 features

History observation: 86 + 100 = 186 features

The centralized critic architecture remains unchanged.

The method uses explicit temporal features rather than
a recurrent neural network or online policy adaptation.

## Reward Design

Two reward configurations are investigated.

### Reward A: Progression Reward

- Scoring: +1
- Conceding: -1
- Signed ball progression shaping

### Reward B: Dense Reward

- Scoring: +1
- Conceding: -1
- Maintaining possession: +0.001
- Recovering possession from the opponent: +0.02
- Losing possession to the opponent: -0.02
- Signed ball progression shaping

Reward shaping is applied under specified normal-play
conditions.

## Experimental Design

A 2 x 2 factorial design separates the effects of
opponent-history augmentation and reward design.

| Model | Opponent History | Reward | Training Steps |
|---|---|---|---:|
| Baseline A | No | Progression | 500,000 |
| History A | Yes | Progression | 500,000 |
| Baseline B | No | Dense | 500,000 |
| History B | Yes | Dense | 500,000 |

Total formal training: 2,000,000 environment steps.

Each trained model is evaluated across four opponent
scenarios using 50 evaluation seeds per scenario.

Total main evaluation: 800 matches.

An additional 80-match pilot evaluation was conducted.

All evaluation policies are frozen, with no online
parameter updates.

## Training Configuration

| Hyperparameter | Value |
|---|---:|
| Training seed | 42 |
| Rollout length | 2048 |
| Learning rate | 0.0003 |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| PPO clipping ratio | 0.2 |
| PPO epochs | 4 |
| Minibatch size | 256 time steps |
| Entropy coefficient | 0.01 |
| Value loss coefficient | 0.5 |
| Maximum gradient norm | 0.5 |
| Hidden layer size | 128 |
| History window | 10 |

## Experimental Results

### Training Performance

![Training performance](figures/four_model_goal_difference.png)

### Frozen Policy Evaluation

Results averaged across the four evaluation scenarios:

| Metric | Baseline A | History A | Baseline B | History B |
|---|---:|---:|---:|---:|
| Goal difference | -1.68 | -2.04 | -2.07 | -2.04 |
| Possession rate | 4.94% | 2.70% | 2.77% | 3.76% |
| Ball recoveries | 7.79 | 5.33 | 5.33 | 6.51 |
| Ball progression | 0.1191 | 0.0707 | 0.0592 | 0.1149 |
| Pass attempts | 3.345 | 2.570 | 2.175 | 3.155 |
| Shot attempts | 1.490 | 1.740 | 1.250 | 1.655 |

### Reward-History Interaction

![Possession rate](figures/factorial_possession_rate.png)

![History effect](figures/effect_possession_rate.png)

Opponent-history augmentation reduced possession by
approximately 2.24 percentage points under Reward A,
but increased possession by approximately 0.99 percentage
points under Reward B.

Significant reward-history interactions were observed for:

- Possession rate
- Ball recoveries
- Ball progression
- Pass attempts

These interactions remained statistically significant
after Holm correction.

### Tactical Adaptation

![Forward tactical switch](figures/adaptation_random_switch_possession.png)

![Reverse tactical switch](figures/adaptation_reverse_switch_possession.png)

Tactical adaptation was evaluated using event-aligned
pre-switch and post-switch performance, paired comparisons,
and stationary opponent references.

The experiment did not establish statistically reliable
improvements in tactical adaptation after multiple-testing
correction.

## Statistical Analysis

The evaluation framework includes:

- Paired comparisons using common evaluation seeds
- 20,000 bootstrap resamples
- 50,000 Monte Carlo sign-flip samples for the main tests
- 95% confidence intervals
- Holm multiple-testing correction
- Difference-in-differences analysis
- Reward-history interaction analysis
- Stationary-reference adjustment
- Event-aligned behavioral trajectories

## Key Findings

1. Opponent-history information alone does not guarantee
   improved tactical adaptation.

2. Reward design significantly influences how policies
   benefit from additional opponent information.

3. Dense rewards improved several behavioral metrics
   for history-augmented policies relative to their
   corresponding baseline.

4. Improved overall behavioral performance does not
   necessarily imply improved adaptation after a
   tactical switch.

5. No statistically reliable tactical adaptation
   improvement was established in the main experiment.

## Limitations

- One training seed per experimental condition
- Limited training budget and overall football performance
- Scripted opponents rather than independently learning opponents
- History augmentation increases actor parameter count
- Engineered features and temporal information are not
  independently isolated
- Reward weights were selected experimentally
- Passing and shooting metrics measure action attempts
  rather than successful outcomes
- Statistical inference is conditional on the trained policies

Future work could investigate multiple training seeds,
capacity-matched ablations, recurrent policies,
attention-based opponent modeling, and self-play.

## Repository Structure

```text
multi-agent-football-mappo/
├── envs/
│   ├── custom_3_vs_3.py
│   ├── football_wrapper.py
│   ├── history_wrapper.py
│   ├── observation.py
│   ├── opponent_history.py
│   └── reward.py
├── models/
│   ├── mappo.py
│   ├── buffer.py
│   └── ppo.py
├── opponents/
│   ├── rule_based.py
│   └── switching.py
├── scripts/
│   ├── train_mappo.py
│   ├── 09_evaluate.py
│   ├── 18_compare_training.py
│   ├── 19_evaluate_dense.py
│   ├── 20_factorial_analysis.py
│   └── 21_tactical_adaptation.py
├── checkpoints/
├── figures/
├── results/
├── Dockerfile
├── Dockerfile.patch
├── Dockerfile.scenario
├── Dockerfile.training
└── README.md
```

## Installation

The original experiments were conducted on an ARM64
MacBook Air using Docker and CPU-based PyTorch.

Install Git and Docker before proceeding.

Clone this repository and enter its root directory.

Google Research Football is maintained separately:

```bash
git clone https://github.com/google-research/football.git football
git -C football checkout 3d9e754720a95621bba6475c4d3b0d56fe919014
```

Build the four Docker images in sequence:

```bash
docker build --platform linux/arm64 \
  -t multi-agent-grf:v1 -f Dockerfile .

docker build --platform linux/arm64 \
  -t multi-agent-grf:v2 -f Dockerfile.patch .

docker build --platform linux/arm64 \
  -t multi-agent-grf:v3 -f Dockerfile.scenario .

docker build --platform linux/arm64 \
  -t multi-agent-grf:v4 -f Dockerfile.training .
```

The build procedure was developed for ARM64.
Other platforms have not been independently validated.

## Environment Test

```bash
docker run --rm --platform linux/arm64 \
  -v "$PWD":/workspace -w /workspace \
  multi-agent-grf:v4 python3 scripts/01_test_grf.py
```

## Training

Run the following commands from the repository root.

Define a helper function:

```bash
run_grf() {
  docker run --rm --platform linux/arm64 \
    -v "$PWD":/workspace -w /workspace \
    multi-agent-grf:v4 python3 "$@"
}
```

### Baseline A

```bash
run_grf scripts/train_mappo.py \
  --model baseline \
  --steps 500000 \
  --rollout 2048 \
  --opponent random_switch \
  --seed 42 \
  --reward-mode progression \
  --name baseline_500k_seed42
```

### History A

```bash
run_grf scripts/train_mappo.py \
  --model history \
  --history-window 10 \
  --steps 500000 \
  --rollout 2048 \
  --opponent random_switch \
  --seed 42 \
  --reward-mode progression \
  --name history_500k_seed42
```

### Baseline B

```bash
run_grf scripts/train_mappo.py \
  --model baseline \
  --steps 500000 \
  --rollout 2048 \
  --opponent random_switch \
  --seed 42 \
  --reward-mode dense \
  --name baseline_dense_500k_seed42
```

### History B

```bash
run_grf scripts/train_mappo.py \
  --model history \
  --history-window 10 \
  --steps 500000 \
  --rollout 2048 \
  --opponent random_switch \
  --seed 42 \
  --reward-mode dense \
  --name history_dense_500k_seed42
```

Training commands may overwrite existing experiment
outputs with matching names.

## Evaluation

Four final trained checkpoints are included.

Evaluate Reward A models:

```bash
run_grf scripts/09_evaluate.py \
  --episodes 50 \
  --seed 3000 \
  --name expanded_eval
```

Evaluate Reward B models:

```bash
run_grf scripts/19_evaluate_dense.py \
  --episodes 50 \
  --seed 3000 \
  --name dense_expanded_eval
```

## Reproduce Main Analysis

```bash
run_grf scripts/18_compare_training.py
run_grf scripts/20_factorial_analysis.py
run_grf scripts/21_tactical_adaptation.py
```

Large step-level trajectory CSV files are excluded from
version control. Run both evaluation commands before
reproducing the full tactical adaptation analysis.

Summary statistics, episode-level results, trained models,
and generated figures are included.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Google Research Football
- Docker
- Git

## References

- Yu et al. The Surprising Effectiveness of PPO in
  Cooperative Multi-Agent Games. NeurIPS, 2022.
  https://arxiv.org/abs/2103.01955

- Kurach et al. Google Research Football:
  A Novel Reinforcement Learning Environment.
  https://arxiv.org/abs/1907.11180

- Schulman et al. Proximal Policy Optimization Algorithms.
  https://arxiv.org/abs/1707.06347

- Schulman et al. High-Dimensional Continuous Control
  Using Generalized Advantage Estimation.
  https://arxiv.org/abs/1506.02438

## Author

I-Chuan Chen

Johns Hopkins University

Research interests: Machine Learning, Reinforcement Learning,
Multi-Agent Systems, Game Theory, and Data Science.

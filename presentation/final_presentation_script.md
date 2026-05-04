# Final Presentation Speaker Script

Target time: about 15 minutes for 28 Beamer pages.

Recommended split for two speakers:
- Speaker 1: slides 1-14, through combined training summary.
- Speaker 2: slides 15-28, comparison, tournament, demo, and conclusion.

## Timing Plan

| Slide | Topic | Target |
| --- | --- | ---: |
| 1 | Title | 0:15 |
| 2 | Project Goal | 0:35 |
| 3 | Model Lineup | 0:30 |
| 4 | Algorithms Roadmap | 0:05 |
| 5 | Regular DQN | 0:45 |
| 6 | DQN Core Equation | 0:50 |
| 7 | Enhanced DQN | 0:30 |
| 8 | Original AlphaZero | 0:40 |
| 9 | Original AlphaZero Core | 0:55 |
| 10 | AlphaZero Variants | 0:35 |
| 11 | Training Results Roadmap | 0:05 |
| 12 | DQN Training Curves | 0:45 |
| 13 | AlphaZero Training Curves | 0:45 |
| 14 | Combined Training Summary | 0:35 |
| 15 | Comparison Roadmap | 0:05 |
| 16 | Logged Win-Rate Comparison | 0:35 |
| 17 | Final Logged Metrics | 0:30 |
| 18 | Tournament Roadmap | 0:05 |
| 19 | Color-Swapped Tournament Setup | 0:35 |
| 20 | Tournament Leaderboard | 0:45 |
| 21 | Pairwise Tournament Results | 0:45 |
| 22 | Color Split | 0:30 |
| 23 | Tournament Summary | 0:35 |
| 24 | Takeaways Roadmap | 0:05 |
| 25 | Takeaways | 0:40 |
| 26 | Live Demo | 1:00 |
| 27 | Limitations And Next Steps | 0:40 |
| 28 | Conclusion | 0:20 |
| **Total** |  | **15:00** |

## Slide-By-Slide Script

### Slide 1: Title

Good [morning/afternoon]. We are presenting our final project on reinforcement learning for Gomoku. The focus is a compact 6 by 6 board with a 5-in-a-line winning condition, using DQN and AlphaZero-style methods.

### Slide 2: Project Goal

Our goal was to build a controlled research setting for Gomoku where training and evaluation can finish on a single machine. We use standard alternating turns, a 6 by 6 board, and a win condition of five stones in any row, column, or diagonal. We first trained two DQN agents: a regular baseline and a stronger version with a longer training budget. Then we compared three AlphaZero variants using existing training logs and final checkpoints. The central question is how much stronger the enhanced versions become, and how much search matters in a small-board Gomoku setting.

### Slide 3: Model Lineup

Here are the five models in the project. The two DQN agents are value-based: they output a Q-value for every board cell. The regular DQN is our baseline, while the enhanced DQN uses longer training, a larger replay buffer, and slower exploration decay. On the AlphaZero side, the original version uses policy-value learning with MCTS-guided self-play. The version without MCTS removes search and directly uses the policy-value network. The enhanced AlphaZero keeps MCTS and adds tactical logic for immediate wins and blocks.

### Slide 4: Algorithms Roadmap

I will start with the algorithm design: first DQN, then AlphaZero, and then the differences between the enhanced variants.

### Slide 5: Regular DQN

The regular DQN learns an action-value function over board states. The input is encoded from the current player's perspective, so the network sees where its own stones are and where the opponent's stones are. The output has one Q-value for every cell on the 6 by 6 board. Since not every cell is legal, occupied cells are masked out before action selection. Training uses the standard DQN ingredients: epsilon-greedy self-play for exploration, replay-buffer sampling for stability, and a target network for more stable TD targets.

### Slide 6: DQN Core Equation

This slide shows the key DQN update used in our code. During action selection, with probability epsilon we pick a random legal move; otherwise, we choose the legal move with the highest Q-value. The Bellman target is slightly different from a single-agent Atari-style DQN because Gomoku is a two-player zero-sum game. The next observation is from the next player's perspective, so the target subtracts the discounted best next value. We train the online network with Smooth L1 loss between the predicted Q-value and this target, while the target network parameters are synchronized periodically.

### Slide 7: Enhanced DQN

The enhanced DQN does not change the basic architecture or objective. The improvement is mostly in training scale and stability. We increased total training from 40,000 to 800,000 DQN actions, increased replay capacity from 50,000 to 200,000 transitions, slowed down epsilon decay, and used a lower final epsilon. This lets the agent explore for longer and then exploit more consistently near the end of training.

### Slide 8: Original AlphaZero

The original AlphaZero approach is different from DQN because it learns both a policy and a value function. For a board state, the network predicts a probability distribution over moves and a scalar value for the current player. MCTS uses those network outputs to search ahead and produce stronger move targets. Self-play games generate state, policy, and outcome triples, and the network is trained to match both the MCTS policy and the final game result.

### Slide 9: Original AlphaZero Core

These are the two most important AlphaZero equations. In MCTS, each candidate action is selected by maximizing Q plus U. Q is exploitation: the average backed-up value from previous visits. U is exploration: it is larger for actions with high network prior probability and fewer visits. After MCTS finishes, the root visit counts become the policy target. So if a move gets many visits, the neural network is trained to assign it higher probability. The loss combines value error, policy cross-entropy against the MCTS target, and L2 regularization.

### Slide 10: AlphaZero Without MCTS And Enhanced AlphaZero

We then compare two AlphaZero variants. AlphaZero without MCTS removes search, so it tests whether the policy-value network alone can learn strong play. This is important because MCTS is computationally expensive. The enhanced AlphaZero goes in the opposite direction: it keeps MCTS and adds tactical handling for immediate wins and urgent blocks. This is a domain-specific adjustment designed to help the search avoid obviously bad tactical misses.

### Slide 11: Training Results Roadmap

Next we move from algorithms to training curves and logged results.

### Slide 12: DQN Training Curves

For DQN, the most important panel is the logged win rate against the heuristic opponent. The enhanced DQN finishes higher, reaching about 0.875 against the heuristic agent, while the regular DQN finishes around 0.50. The TD loss and Q-gap panels also show that the enhanced run has more time to settle. The epsilon panel confirms the exploration schedule: the enhanced model decays more slowly and ends at a lower exploration rate.

### Slide 13: AlphaZero Training Curves

For AlphaZero, we track loss, entropy, KL divergence, and best logged win ratio against pure MCTS. The enhanced AlphaZero reaches the strongest logged AlphaZero result, while AlphaZero without MCTS remains weak. The important takeaway is that removing search makes the model much less competitive. In this setting, MCTS is not just an evaluation trick; it is a major part of the training signal.

### Slide 14: Combined Training Summary

This combined view puts the logged results side by side. The DQN curves show that the stronger training budget matters. The AlphaZero curves show that search guidance matters. At this stage, these comparisons are still not fully apples-to-apples because DQN and AlphaZero were evaluated against different logged opponents, so we later use a tournament to compare all five directly.

### Slide 15: Comparison Roadmap

Now we summarize the logged evaluations before moving to the direct tournament.

### Slide 16: Logged Win-Rate Comparison

This chart compares final and best logged win rates across all five models. The DQN values are against the heuristic opponent, while the AlphaZero values are against pure MCTS. Because the opponents differ, this is useful for understanding each training run, but it should not be treated as a true head-to-head ranking. Still, it shows two clear patterns: enhanced DQN improves over regular DQN, and enhanced AlphaZero improves over the original AlphaZero logged result.

### Slide 17: Final Logged Metrics

The table gives the exact logged values. Enhanced DQN finishes at 0.875 against the heuristic opponent, compared with 0.50 for regular DQN. Among the AlphaZero runs, enhanced AlphaZero has the highest logged win rate and best win rate against pure MCTS. AlphaZero without MCTS has zero logged wins in this evaluation, which motivates the direct tournament comparison.

### Slide 18: Tournament Roadmap

Next is the five-model tournament, where every model plays every other model in the same environment.

### Slide 19: Color-Swapped Tournament Setup

To make the comparison fairer, we ran a color-swapped round-robin tournament. Each unordered pair played 20 games with one color assignment and 20 games with the colors swapped, for 40 games per pair and 400 games total. The main metric is score rate: a win is 1 point, a draw is half a point, and a loss is zero. We also report bootstrap 95 percent confidence intervals over per-game scores.

### Slide 20: Tournament Leaderboard

The tournament leaderboard gives the most direct ranking. Enhanced DQN has the top aggregate score rate at 0.75. Original AlphaZero and enhanced AlphaZero are close behind, around 0.69 and 0.68. Regular DQN is lower at about 0.35, and AlphaZero without MCTS is much lower. This supports the same conclusion from training logs: stronger DQN training helps, and AlphaZero needs search to be competitive.

### Slide 21: Pairwise Tournament Results

The heatmap shows the pairwise score rate for each row model against each column model. It helps reveal matchups that the aggregate leaderboard hides. Enhanced DQN performs strongly across the board. Original and enhanced AlphaZero are close to each other. AlphaZero without MCTS loses badly to the other models, which reinforces the role of MCTS as a critical component rather than an optional add-on.

### Slide 22: Color Split

This plot checks whether performance depends heavily on playing black or white. Since Gomoku can have first-player advantages, color swapping matters. The split gives us more confidence that the tournament ranking is not just an artifact of one model receiving the better color more often. It also helps identify models whose play is more sensitive to turn order.

### Slide 23: Tournament Summary

This table summarizes the tournament numerically. Enhanced DQN scores 0.75 overall with 80 wins and 80 draws across 160 games. Original and enhanced AlphaZero are close behind. Regular DQN wins fewer games but still draws often enough to stay above AlphaZero without MCTS. The confidence intervals show uncertainty, but the broad ordering is clear.

### Slide 24: Takeaways Roadmap

Now we wrap up with the main conclusions, a short live demo, and limitations.

### Slide 25: Takeaways

The first takeaway is that extending the DQN training budget substantially improved performance. The second is that MCTS was essential for AlphaZero in this project: the model without MCTS performed poorly. Third, the tactical enhancement improved the logged AlphaZero result, but in the full tournament enhanced DQN was the strongest overall. Finally, the compact 6 by 6 setting made it possible to train, evaluate, and compare several models quickly enough for a course project.

### Slide 26: Live Demo

For the demo, I will briefly switch to the local Gomoku interface. The goal is not to play a perfect game live, but to show that the trained agent loads into the same 6 by 6 environment used for evaluation. I will make a move, then the bot responds with a legal move selected by the trained DQN. As we step through a few turns, notice that occupied cells are unavailable and the agent is making decisions on the compact five-in-a-line board. This connects the training curves and tournament results back to an actual playable agent.

If the demo is already open, say: "Here is the 6 by 6 board. I make a human move, and the DQN responds. The board state updates after every action, and the game ends once a player makes five in a row or the board fills."

### Slide 27: Limitations And Next Steps

There are several limitations. The logged training metrics use different evaluation opponents, which is why the tournament is important. The AlphaZero MCTS evaluation is much slower because it uses 400 playouts per move. The confidence intervals are empirical bootstrap intervals, so they quantify variation over the games we ran, not all possible games. For future work, the biggest improvement would be retraining all models with multiple random seeds and reporting seed variance.

### Slide 28: Conclusion

In conclusion, on 6 by 6 Gomoku, more DQN training budget clearly improved performance, search was critical for AlphaZero, and the tournament gave us a shared evaluation setting for all five models. Thank you.

## Optional Demo Setup Line

If you need to launch the local play interface before presenting:

```bash
conda run -n gomoku310 python scripts/play.py --artifacts-root artifacts
```

Then open the Gradio URL printed in the terminal.

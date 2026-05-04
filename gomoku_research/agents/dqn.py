from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gomoku_research.env.gomoku import GomokuEnv
from gomoku_research.utils.checkpoint import load_checkpoint


class DQNNet(nn.Module):
    def __init__(self, board_size: int = 9, channels: int = 64):
        super().__init__()
        self.board_size = int(board_size)
        self.channels = int(channels)
        self.action_size = self.board_size * self.board_size
        self.features = nn.Sequential(
            nn.Conv2d(2, self.channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.channels * self.board_size * self.board_size, 256),
            nn.ReLU(),
            nn.Linear(256, self.action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    next_legal_mask: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.buffer: Deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, *args, **kwargs) -> None:
        self.buffer.append(Transition(*args, **kwargs))

    def sample(self, batch_size: int) -> Transition:
        batch = random.sample(self.buffer, batch_size)
        obs = np.stack([t.obs for t in batch]).astype(np.float32)
        actions = np.array([t.action for t in batch], dtype=np.int64)
        rewards = np.array([t.reward for t in batch], dtype=np.float32)
        next_obs = np.stack([t.next_obs for t in batch]).astype(np.float32)
        next_masks = np.stack([t.next_legal_mask for t in batch]).astype(np.float32)
        dones = np.array([t.done for t in batch], dtype=np.float32)
        return Transition(obs, actions, rewards, next_obs, next_masks, dones)  # type: ignore[arg-type]


def resolve_torch_device(device: str | torch.device = 'cpu') -> torch.device:
    if isinstance(device, torch.device):
        return device
    requested = str(device).lower().strip()
    if requested in {'auto', ''}:
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if requested in {'gpu', 'cuda'} or requested.startswith('cuda'):
        if torch.cuda.is_available():
            return torch.device(requested.replace('gpu', 'cuda'))
        return torch.device('cpu')
    return torch.device(requested)


class DQNAgent:
    def __init__(self, model: DQNNet, device: str | torch.device = 'cpu'):
        self.device = resolve_torch_device(device)
        self.model = model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, ckpt_path: str | Path, device: str | torch.device = 'cpu') -> 'DQNAgent':
        device = resolve_torch_device(device)
        payload = load_checkpoint(ckpt_path, map_location=device)
        cfg = payload.get('config', {})
        board_size = int(cfg.get('env', {}).get('board_size', 9))
        channels = int(cfg.get('model', {}).get('channels', 64))
        model = DQNNet(board_size=board_size, channels=channels)
        model.load_state_dict(payload['model_state'])
        model.eval()
        return cls(model, device=device)

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs[None], dtype=torch.float32, device=self.device)
        q = self.model(x).squeeze(0).detach().cpu().numpy()
        return q

    def select_action(self, env: GomokuEnv, epsilon: float = 0.0, return_info: bool = False, **kwargs):
        legal_mask = env.legal_action_mask().astype(bool)
        legal = np.flatnonzero(legal_mask)
        info: Dict[str, float] = {'epsilon': float(epsilon)}
        if len(legal) == 0:
            raise RuntimeError('No legal actions available.')
        if np.random.rand() < epsilon:
            action = int(np.random.choice(legal))
            info['policy_entropy'] = float(np.log(len(legal)))
            return (action, info) if return_info else action

        q = self.q_values(env.get_observation())
        if q.shape[0] != legal_mask.shape[0]:
            raise ValueError(
                f'DQN output size {q.shape[0]} does not match env action size {legal_mask.shape[0]}. '
                f'This usually means the checkpoint board_size does not match the environment board_size.'
            )
        masked_q = q.copy()
        masked_q[~legal_mask] = -1e9
        action = int(np.argmax(masked_q))
        logits = masked_q[legal_mask]
        logits = logits - logits.max(initial=0.0)
        probs = np.exp(logits)
        probs = probs / max(probs.sum(), 1e-8)
        info['q_mean'] = float(np.mean(q[legal_mask]))
        info['q_max'] = float(np.max(q[legal_mask]))
        info['policy_entropy'] = float(-(probs * np.log(probs + 1e-8)).sum())
        return (action, info) if return_info else action


class DQNTrainer:
    def __init__(
        self,
        online_net: DQNNet,
        target_net: DQNNet,
        optimizer: torch.optim.Optimizer,
        device: str | torch.device = 'cpu',
        gamma: float = 0.99,
        grad_clip: float = 5.0,
    ):
        self.device = resolve_torch_device(device)
        self.online_net = online_net.to(self.device)
        self.target_net = target_net.to(self.device)
        self.optimizer = optimizer
        self.gamma = float(gamma)
        self.grad_clip = float(grad_clip)

    def train_step(self, batch: Transition) -> Dict[str, float]:
        obs = torch.as_tensor(batch.obs, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.action, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch.reward, dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch.next_obs, dtype=torch.float32, device=self.device)
        next_masks = torch.as_tensor(batch.next_legal_mask, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch.done, dtype=torch.float32, device=self.device)

        q = self.online_net(obs)
        chosen_q = q.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_target = self.target_net(next_obs)
            if next_q_target.shape != next_masks.shape:
                raise ValueError(
                    f'Target Q shape {tuple(next_q_target.shape)} does not match legal mask shape '
                    f'{tuple(next_masks.shape)}. Check board_size/action_size consistency.'
                )
            masked_next_q = next_q_target + (next_masks - 1.0) * 1e9
            max_next_q = masked_next_q.max(dim=1).values
            targets = rewards + (1.0 - dones) * (-self.gamma * max_next_q)

        loss = F.smooth_l1_loss(chosen_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        with torch.no_grad():
            online_next = self.online_net(next_obs)
            online_masked_next = online_next + (next_masks - 1.0) * 1e9
            online_next_q = online_masked_next.max(dim=1).values
            q_gap = (online_next_q - max_next_q).abs().mean().item()
        return {
            'td_loss': float(loss.item()),
            'q_mean': float(chosen_q.mean().item()),
            'q_target_mean': float(targets.mean().item()),
            'online_target_q_gap': float(q_gap),
        }

    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

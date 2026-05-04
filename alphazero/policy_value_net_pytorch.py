# -*- coding: utf-8 -*-
"""
An implementation of the policy-value network in PyTorch.

Updated for:
- modern PyTorch
- 9x9 Gomoku support through board_width * board_height
- CPU / CUDA / auto device selection
"""

from __future__ import print_function

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


def resolve_device(use_gpu=False, device=None):
    """
    Resolve device in a backward-compatible way.

    Existing code can still pass use_gpu=True/False.
    New code can pass device='auto', 'cuda', 'cuda:0', or 'cpu'.
    """
    if device is None:
        if use_gpu == "auto":
            device = "auto"
        elif use_gpu:
            device = "cuda"
        else:
            device = "cpu"

    requested = str(device).lower().strip()

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if requested in ("gpu", "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build or use device='cpu'."
            )
        return torch.device("cuda")

    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "%s was requested, but torch.cuda.is_available() is False." % requested
            )
        return torch.device(requested)

    return torch.device(requested)


def set_learning_rate(optimizer, lr):
    """Sets the learning rate to the given value."""
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


class Net(nn.Module):
    """Policy-value network module."""

    def __init__(self, board_width, board_height):
        super(Net, self).__init__()

        self.board_width = int(board_width)
        self.board_height = int(board_height)
        action_size = self.board_width * self.board_height

        # common layers
        self.conv1 = nn.Conv2d(4, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # action policy layers
        self.act_conv1 = nn.Conv2d(128, 4, kernel_size=1)
        self.act_fc1 = nn.Linear(4 * action_size, action_size)

        # state value layers
        self.val_conv1 = nn.Conv2d(128, 2, kernel_size=1)
        self.val_fc1 = nn.Linear(2 * action_size, 64)
        self.val_fc2 = nn.Linear(64, 1)

    def forward(self, state_input):
        # common layers
        x = F.relu(self.conv1(state_input))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # action policy layers
        x_act = F.relu(self.act_conv1(x))
        x_act = x_act.view(-1, 4 * self.board_width * self.board_height)
        x_act = F.log_softmax(self.act_fc1(x_act), dim=1)

        # state value layers
        x_val = F.relu(self.val_conv1(x))
        x_val = x_val.view(-1, 2 * self.board_width * self.board_height)
        x_val = F.relu(self.val_fc1(x_val))
        x_val = torch.tanh(self.val_fc2(x_val))

        return x_act, x_val


class PolicyValueNet(object):
    """Policy-value network wrapper."""

    def __init__(self, board_width, board_height, model_file=None,
                 use_gpu=False, device=None):
        self.board_width = int(board_width)
        self.board_height = int(board_height)
        self.action_size = self.board_width * self.board_height
        self.device = resolve_device(use_gpu=use_gpu, device=device)
        self.use_gpu = self.device.type == "cuda"

        self.l2_const = 1e-4

        self.policy_value_net = Net(self.board_width, self.board_height).to(self.device)
        self.optimizer = optim.Adam(
            self.policy_value_net.parameters(),
            weight_decay=self.l2_const,
        )

        if model_file:
            net_params = torch.load(model_file, map_location=self.device)
            self.policy_value_net.load_state_dict(net_params)

    def policy_value(self, state_batch):
        """
        input: a batch of states
        output: a batch of action probabilities and state values
        """
        self.policy_value_net.eval()

        state_batch = np.asarray(state_batch, dtype=np.float32)
        state_tensor = torch.from_numpy(state_batch).to(self.device)

        with torch.no_grad():
            log_act_probs, value = self.policy_value_net(state_tensor)
            act_probs = torch.exp(log_act_probs).detach().cpu().numpy()
            values = value.detach().cpu().numpy()

        return act_probs, values

    def policy_value_fn(self, board):
        """
        input: board
        output: a list of (action, probability) tuples for each available
        action and the score of the board state
        """
        self.policy_value_net.eval()

        legal_positions = board.availables
        current_state = np.ascontiguousarray(
            board.current_state().reshape(
                -1, 4, self.board_width, self.board_height
            ).astype(np.float32)
        )
        state_tensor = torch.from_numpy(current_state).to(self.device)

        with torch.no_grad():
            log_act_probs, value = self.policy_value_net(state_tensor)
            act_probs = torch.exp(log_act_probs).detach().cpu().numpy().flatten()
            value = float(value.detach().cpu().numpy()[0][0])

        act_probs = zip(legal_positions, act_probs[legal_positions])
        return act_probs, value

    def train_step(self, state_batch, mcts_probs, winner_batch, lr):
        """Perform one training step."""
        self.policy_value_net.train()

        state_batch = np.asarray(state_batch, dtype=np.float32)
        mcts_probs = np.asarray(mcts_probs, dtype=np.float32)
        winner_batch = np.asarray(winner_batch, dtype=np.float32)

        state_tensor = torch.from_numpy(state_batch).to(self.device)
        mcts_probs_tensor = torch.from_numpy(mcts_probs).to(self.device)
        winner_tensor = torch.from_numpy(winner_batch).to(self.device)

        self.optimizer.zero_grad(set_to_none=True)
        set_learning_rate(self.optimizer, lr)

        log_act_probs, value = self.policy_value_net(state_tensor)

        value_loss = F.mse_loss(value.view(-1), winner_tensor)
        policy_loss = -torch.mean(torch.sum(mcts_probs_tensor * log_act_probs, dim=1))
        loss = value_loss + policy_loss

        loss.backward()
        self.optimizer.step()

        entropy = -torch.mean(
            torch.sum(torch.exp(log_act_probs) * log_act_probs, dim=1)
        )

        return float(loss.item()), float(entropy.item())

    def get_policy_param(self):
        return self.policy_value_net.state_dict()

    def save_model(self, model_file):
        """Save model params to file."""
        net_params = self.get_policy_param()
        torch.save(net_params, model_file)

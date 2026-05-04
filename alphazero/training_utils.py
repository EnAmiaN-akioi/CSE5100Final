# -*- coding: utf-8 -*-
"""Small helpers shared by the experiment training scripts."""

from __future__ import print_function
import os


CSV_FIELDS = [
    'batch',
    'episode_len',
    'buffer_size',
    'loss',
    'entropy',
    'kl',
    'lr_multiplier',
    'explained_var_old',
    'explained_var_new',
    'evaluated',
    'pure_mcts_playout_num',
    'eval_win',
    'eval_loss',
    'eval_tie',
    'win_ratio',
    'best_win_ratio',
    'current_model_saved',
    'best_model_saved',
]


def ensure_parent_dir(path):
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)


def _csv_value(value):
    if value is None:
        return ''
    if isinstance(value, bool):
        value = int(value)
    text = str(value)
    if any(char in text for char in [',', '"', '\n', '\r']):
        text = '"' + text.replace('"', '""') + '"'
    return text


class CSVLogger(object):
    """Append one training-progress row per batch."""

    def __init__(self, path, fields=None):
        self.path = path
        self.fields = fields or CSV_FIELDS
        ensure_parent_dir(self.path)
        if not os.path.exists(self.path) or os.path.getsize(self.path) == 0:
            self._write_values(self.fields)

    def log(self, row):
        self._write_values([row.get(field, '') for field in self.fields])

    def _write_values(self, values):
        with open(self.path, 'a') as log_file:
            log_file.write(','.join(_csv_value(value) for value in values))
            log_file.write('\n')

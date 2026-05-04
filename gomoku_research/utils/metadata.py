from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def get_git_hash(repo_dir: str | Path | None = None) -> str:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return 'unknown'


def get_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        'platform': platform.platform(),
        'python': platform.python_version(),
        'processor': platform.processor(),
        'hostname': platform.node(),
        'cuda_available': False,
    }
    if torch is not None:
        info['torch'] = torch.__version__
        info['cuda_available'] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info['gpu_name'] = torch.cuda.get_device_name(0)
            info['gpu_count'] = torch.cuda.device_count()
    return info


def make_run_dir(root: str | Path, run_name: str) -> Path:
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = Path(root) / f'{run_name}_{ts}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_run_metadata(run_dir: str | Path, cfg: Dict[str, Any], seed: int, repo_dir: str | Path | None = None) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    metadata = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'seed': int(seed),
        'git_hash': get_git_hash(repo_dir),
        'hardware': get_hardware_info(),
        'config': cfg,
        'pid': os.getpid(),
    }
    with (run_dir / 'metadata.json').open('w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    return metadata

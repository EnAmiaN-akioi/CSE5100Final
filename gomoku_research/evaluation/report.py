from __future__ import annotations

import json
from pathlib import Path
from typing import List


def build_markdown_report(run_dirs: List[str | Path], output_path: str | Path) -> Path:
    lines = ['# Gomoku DQN Experiment Report', '']
    for run_dir in [Path(p) for p in run_dirs]:
        lines.append(f'## Run: `{run_dir.name}`')
        summary_path = run_dir / 'summary.json'
        metadata_path = run_dir / 'metadata.json'
        resolved_config_path = run_dir / 'resolved_config.yaml'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            lines.append('### Summary')
            for k, v in summary.items():
                lines.append(f'- **{k}**: {v}')
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            lines.append('### Reproducibility')
            lines.append(f"- **seed**: {metadata.get('seed')}")
            lines.append(f"- **git_hash**: {metadata.get('git_hash')}")
            hardware = metadata.get('hardware', {})
            lines.append(f"- **hardware**: {hardware}")
        if resolved_config_path.exists():
            lines.append('### Config')
            lines.append(f'- **resolved_config**: `{resolved_config_path}`')
        lines.append('')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(lines), encoding='utf-8')
    return output_path

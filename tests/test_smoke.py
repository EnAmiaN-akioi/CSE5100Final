import tempfile
from pathlib import Path

from gomoku_research.utils.config import load_config
from gomoku_research.utils.metadata import make_run_dir, save_run_metadata


def test_dry_run_metadata_written():
    tmp = Path(tempfile.mkdtemp())
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs' / 'dqn' / 'smoke.yaml')
    run_dir = make_run_dir(tmp, 'dryrun')
    meta = save_run_metadata(run_dir, cfg, seed=123)
    assert (run_dir / 'metadata.json').exists()
    assert meta['seed'] == 123


def test_official_dqn_configs_use_seed42_and_6x6_board():
    root = Path(__file__).resolve().parents[1]
    for name in ('base.yaml', 'strong.yaml'):
        cfg = load_config(root / 'configs' / 'dqn' / name)
        assert cfg['agent'] == 'dqn'
        assert cfg['seed'] == 42
        assert cfg['env']['board_size'] == 6
        assert cfg['env']['win_length'] == 5

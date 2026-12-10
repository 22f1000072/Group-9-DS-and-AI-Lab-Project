"""Basic shape and structural tests for the DSAI Lab Project."""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def _manifests():
    """The split manifests written by scripts/preprocess.py; skip the data tests when the datasets are not prepared."""
    import pytest
    d = project_root / "data" / "processed" / "manifests"
    if not (d / "train.csv").exists():
        pytest.skip("datasets not prepared (run scripts/download_data2.py and scripts/preprocess.py)")
    return d


def test_data_splits_no_overlap():
    """Train, validation and test share no utterance and no speaker (LibriSpeech splits are speaker-disjoint)."""
    import pandas as pd
    d = _manifests()
    parts = {n: pd.read_csv(d / f"{n}.csv", usecols=["audio_id", "speaker_id"]) for n in ("train", "valid", "test")}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(parts[a].audio_id) & set(parts[b].audio_id), f"utterances shared by {a} and {b}"
            assert not set(parts[a].speaker_id) & set(parts[b].speaker_id), f"speakers shared by {a} and {b}"


def test_config_files_exist():
    """Test that required config files exist."""
    configs_dir = project_root / "configs"
    
    required_configs = ["data.yaml", "model.yaml", "training.yaml"]
    
    for config_file in required_configs:
        config_path = configs_dir / config_file
        assert config_path.exists(), f"Required config not found: {config_path}"
    
    print("✓ Test: All required config files exist")


def test_script_imports():
    """Test that key scripts can be imported without errors."""
    scripts_dir = project_root / "scripts"
    
    # Test that scripts have valid Python syntax
    for script in ["download_data.py", "preprocess.py"]:
        script_path = scripts_dir / script
        assert script_path.exists(), f"Script not found: {script_path}"
        
        # Try to compile the file
        try:
            with open(script_path, "r") as f:
                compile(f.read(), script_path.name, "exec")
            print(f"✓ Test: {script} has valid Python syntax")
        except SyntaxError as e:
            print(f"✗ Test: {script} has syntax error: {e}")
            raise
    
    print("✓ Test: All scripts have valid syntax")


def test_data_directory_structure():
    """After preprocessing, data/ holds the raw downloads and the processed manifests and noise banks."""
    d = _manifests()
    data_dir = project_root / "data"
    for folder in ("raw", "processed", "processed/manifests", "processed/noise"):
        assert (data_dir / folder).exists(), f"Expected data folder not found: {data_dir / folder}"
    for f in ("test_conditions.csv", "valid_eval.csv", "qc_summary.json"):
        assert (d / f).exists(), f"Expected manifest not found: {d / f}"


def main():
    """Run all tests."""
    print("=" * 50)
    print("Running DSAI Lab Project Tests")
    print("=" * 50)
    
    tests = [
        test_data_splits_no_overlap,
        test_config_files_exist,
        test_script_imports,
        test_data_directory_structure,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ Test failed: {test.__name__}: {e}")
            failed += 1
    
    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50)
    
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
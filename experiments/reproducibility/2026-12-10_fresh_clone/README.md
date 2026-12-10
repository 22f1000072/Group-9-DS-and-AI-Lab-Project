# Reproduction run, 10 December 2026: fresh clone, fresh environment

Performed by Gulshan Kumar (G.K.) on the group's server in a separate directory and shell; summary in
[REPRODUCIBILITY.md](../../../REPRODUCIBILITY.md) §4–§5.

| File | Content |
| :---- | :---- |
| [REPRO_REPORT.md](REPRO_REPORT.md) | the result: 32 checks, reported vs reproduced, issues and environment |
| [comparison.csv](comparison.csv) | the same comparison as a table |
| `logs/00_environment.txt`, `logs/00_pip_freeze.txt` | machine, commit, Python, GPU and every installed package version |
| `logs/01_install.log`, `logs/01b_install_kenlm.log` | `make install` in a new venv; the kenlm failure and its resolution |
| `logs/main_steps.log` | start and end time of every step |
| `logs/02_…` to `logs/08_…` | the log of each step (tests, preprocessing, evaluation, LM, detector, app) |
| `logs/failed_first_attempt/` | logs of the attempts that failed before the issues were resolved (kept for transparency) |
| `logs/fix_checks/` | checks of the three fixes made after the run |
| `scripts/` | the scripts used for this run (paths are those of this server) |

**How it was isolated:** a fresh `git clone` of commit `e515a6d` from GitHub into `/home/user1/DSAI/verify_repro/`;
a new virtual environment built with `make install`; the clone's own Hugging Face cache and `data/processed/`; the raw
datasets (downloaded earlier with `scripts/download_data2.py`) linked read-only. Before and after the run the working
copy was checked: git status, SHA-256 of all 611 tracked files and size and time of all 66,121 raw data files were
unchanged.

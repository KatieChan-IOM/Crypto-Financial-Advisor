"""Train the fold-1 PPO prototype from a frozen snapshot.

Run python scripts/train_ppo.py --config configs/proto.yaml from a source
checkout (an editable install); add --seeds for 3 to 20 explicit seeds (use at
least 10 for results on project data).
Each seed is a trial in ledger.csv, whatever its outcome.
"""

from advisor.training.run import main

if __name__ == "__main__":
    main()

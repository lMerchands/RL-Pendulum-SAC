import pandas as pd

from src.policies import load_sac_policy
from src.train import train


def test_train_writes_model_and_monitor_log(tmp_path):
    models, results = tmp_path / "models", tmp_path / "results"
    train(seed=1, timesteps=400, models_dir=models, results_dir=results)
    log = pd.read_csv(results / "training_seed1.monitor.csv", skiprows=1)
    assert log["l"].tolist() == [200, 200]
    assert load_sac_policy(1, models)

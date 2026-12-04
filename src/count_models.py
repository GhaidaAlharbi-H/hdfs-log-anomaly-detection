import joblib
import numpy as np
import torch
from torch import nn


class Autoencoder(nn.Module):

    def __init__(self, input_size, bottleneck_size, hidden_size=64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, bottleneck_size)
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def count_features(sequences, event_to_index, unknown_index, num_features):
    counts = np.zeros((len(sequences), num_features), dtype=np.float32)

    for i, sequence in enumerate(sequences):
        for event in sequence:
            counts[i, event_to_index.get(event, unknown_index)] += 1

    return counts


def load_count_models(models_dir):
    scaler = joblib.load(f"{models_dir}/scaler.pkl")
    iso = joblib.load(f"{models_dir}/isolation_forest.pkl")
    iso_config = joblib.load(f"{models_dir}/isolation_forest_config.pkl")
    ae_config = joblib.load(f"{models_dir}/autoencoder_config.pkl")

    ae = Autoencoder(ae_config["input_size"], ae_config["bottleneck_size"],
                     ae_config.get("hidden_size", 64))
    ae.load_state_dict(torch.load(f"{models_dir}/autoencoder.pth",
                                  map_location="cpu", weights_only=True))
    ae.eval()

    return scaler, iso, iso_config, ae, ae_config


def score_counts(counts, scaler, iso, iso_config, ae, ae_config):
    """Returns Isolation Forest scores and Autoencoder reconstruction errors,
    with each model's verdict at its saved threshold."""
    X = scaler.transform(counts).astype(np.float32)

    iso_scores = -iso.score_samples(X)

    with torch.no_grad():
        tensor = torch.from_numpy(X)
        ae_errors = torch.mean((tensor - ae(tensor)) ** 2, dim=1).numpy()

    return {
        "iso_score": iso_scores,
        "iso_flag": iso_scores >= iso_config["threshold"],
        "ae_error": ae_errors,
        "ae_flag": ae_errors >= ae_config["threshold"],
    }

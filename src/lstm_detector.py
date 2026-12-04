import joblib
import numpy as np
import torch
from torch import nn


def encode(sequence, event_to_index, unk):
    return [event_to_index.get(e, unk) for e in sequence]


def make_windows(seq_idx, window, pad):
    padded = [pad] * window + list(seq_idx)
    X = [padded[i:i + window] for i in range(len(seq_idx))]
    return X, list(seq_idx)


def build_windows(sequences, event_to_index, unk, window, pad):
    """Returns X (n, window), y (n,) and the block index of each window."""
    X_parts, y_parts, pos_parts = [], [], []

    for b, seq in enumerate(sequences):
        seq_idx = np.array(encode(seq, event_to_index, unk), dtype=np.int64)
        if len(seq_idx) == 0:
            continue
        padded = np.concatenate([np.full(window, pad, dtype=np.int64), seq_idx])
        X = np.lib.stride_tricks.sliding_window_view(padded, window)[:len(seq_idx)]
        X_parts.append(X)
        y_parts.append(seq_idx)
        pos_parts.append(np.full(len(seq_idx), b, dtype=np.int64))

    return (torch.from_numpy(np.concatenate(X_parts).copy()),
            torch.from_numpy(np.concatenate(y_parts)),
            np.concatenate(pos_parts))


class LSTMModel(nn.Module):

    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.input_size = input_size
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = nn.functional.one_hot(x, num_classes=self.input_size).float()
        out, _ = self.lstm(x)
        return self.output(out[:, -1, :])


def window_ranks(model, X, y, unk, batch_size=4096):
    """Rank of the true next event in the model's predictions (0 = top).
    Unknown events always get the worst rank."""
    model.eval()
    ranks = []

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb, yb = X[i:i + batch_size], y[i:i + batch_size]
            scores = model(xb)
            scores[:, unk] = float("-inf")  # unknown is never a valid prediction
            true_score = scores.gather(1, yb.unsqueeze(1))
            rank = (scores > true_score).sum(dim=1)
            rank[yb == unk] = scores.shape[1]
            ranks.append(rank)

    return torch.cat(ranks).numpy()


def block_misses(ranks, block_pos, n_blocks, g):
    return np.bincount(block_pos, weights=(ranks >= g).astype(np.float64),
                       minlength=n_blocks).astype(int)


def block_has_unknown(y, block_pos, n_blocks, unk):
    unknown = (np.asarray(y) == unk).astype(np.float64)
    return np.bincount(block_pos, weights=unknown, minlength=n_blocks) > 0


def make_index_to_text(event_to_index, unk, pad, templates=None):
    index_to_event = {i: e for e, i in event_to_index.items()}

    def index_to_text(i):
        if i == pad:
            return "(start of block)"
        if i == unk:
            return "(unknown event)"
        event_id = index_to_event[i]
        if templates and event_id in templates:
            return f"E{event_id}: {templates[event_id]}"
        return f"E{event_id}"

    return index_to_text


def explain_block(model, sequence, event_to_index, unk, pad, window, g,
                  index_to_text, top_n=3):
    seq_idx = encode(sequence, event_to_index, unk)
    X, y = make_windows(seq_idx, window, pad)

    model.eval()
    with torch.no_grad():
        scores = model(torch.tensor(X, dtype=torch.long))
        scores[:, unk] = float("-inf")

    details = []
    for i, actual in enumerate(y):
        ranked = torch.topk(scores[i], k=max(g, top_n)).indices.tolist()
        if actual == unk or actual not in ranked[:g]:
            details.append({
                "position": i,
                "previous": index_to_text(seq_idx[i - 1] if i > 0 else pad),
                "expected": [index_to_text(t) for t in ranked[:top_n]],
                "actual": index_to_text(actual),
            })
    return details


def load_lstm(models_dir):
    config = joblib.load(f"{models_dir}/lstm_config.pkl")
    model = LSTMModel(config["input_size"], config["hidden_size"],
                      config["num_layers"], config["num_classes"])
    model.load_state_dict(torch.load(f"{models_dir}/lstm.pth",
                                     map_location="cpu", weights_only=True))
    model.eval()
    return model, config


def score_block(model, config, event_to_index, sequence):
    """Returns (misses, verdict). Blocks with an unknown event are always
    flagged, the same rule used by the count-based models."""
    if len(sequence) == 0:
        return 0, 0

    X, y, _ = build_windows([sequence], event_to_index, config["unk"],
                            config["window"], config["pad"])
    misses = int((window_ranks(model, X, y, config["unk"]) >= config["g"]).sum())
    has_unknown = bool((y == config["unk"]).any())
    return misses, int(misses >= config["k"] or has_unknown)

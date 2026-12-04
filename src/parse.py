import re
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

LOG_PATH = "data/raw/HDFS.log"
MAX_LINES = 200_000          # set to None for the full file later

config = TemplateMinerConfig()
config.drain_sim_th = 0.5
config.drain_depth = 4
miner = TemplateMiner(config=config)

rows = []
with open(LOG_PATH, encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        if MAX_LINES and i >= MAX_LINES:
            break
        line = line.strip()
        parts = line.split()
        if len(parts) < 6:
            continue
        content = line.split(": ", 1)[-1]
        blk = re.search(r"(blk_-?\d+)", line)
        # hide block ids so Drain3 doesn't create thousands of templates
        content = re.sub(r"blk_-?\d+", "<BLK>", content)
        result = miner.add_log_message(content)
        rows.append({
            "timestamp": parts[0] + " " + parts[1],
            "block_id": blk.group(1) if blk else None,
            "event_id": result["cluster_id"],
            "template": result["template_mined"],
        })

df = pd.DataFrame(rows)
df["timestamp"] = pd.to_datetime(df["timestamp"], format="%y%m%d %H%M%S")
df.to_parquet("data/parsed.parquet")

print(len(df), "log lines parsed")
print(df["event_id"].nunique(), "templates")
print(df[["event_id", "template"]].drop_duplicates().head(20))
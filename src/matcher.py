import re
import pandas as pd

BLK_RE = re.compile(r"blk_-?\d+")


def build_matcher(templates_path):
    table = pd.read_csv(templates_path)
    rules = []

    for event_id, template in zip(table["event_id"], table["template"]):
        rx = re.escape(template)
        rx = rx.replace(re.escape("<BLK>"), r"blk_-?\d+")
        # Drain replaces whole tokens, so each wildcard is exactly one token
        rx = rx.replace(re.escape("<*>"), r"\S+")
        rx = rx.replace(re.escape(" "), r"\s+")
        rules.append((len(template.replace("<*>", "")), int(event_id),
                      re.compile("^" + rx + "$")))

    # try the most specific templates first
    rules.sort(key=lambda r: r[0], reverse=True)
    return rules


def match_content(content, rules):
    for _, event_id, rx in rules:
        if rx.match(content):
            return event_id
    return None


def parse_log_lines(lines, rules):
    """Groups log lines by block ID. Unmatched lines are stored as -1."""
    blocks = {}

    for line in lines:
        line = line.strip()
        if len(line.split()) < 6:
            continue
        content = line.split(": ", 1)[-1]
        event_id = match_content(content, rules)
        for block_id in set(BLK_RE.findall(line)):
            blocks.setdefault(block_id, []).append(
                event_id if event_id is not None else -1)

    return blocks

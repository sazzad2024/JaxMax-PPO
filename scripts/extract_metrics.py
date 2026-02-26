import re
import os

log_file = "train_real.log"
csv_file = "restored_metrics.csv"

# First, read existing chunks to avoid duplicates
existing_chunks = set()
if os.path.exists(csv_file):
    with open(csv_file, "r") as f:
        lines = f.readlines()[1:] # skip header
        for line in lines:
            if line.strip():
                existing_chunks.add(int(line.split(",")[0]))

with open(log_file, "r") as f:
    content = f.read()

pattern = r"Chunk (\d+) Finished.*?Reward=([-\d\.]+), Loss=([-\d\.]+), Entropy=([-\d\.]+)"
matches = re.findall(pattern, content, re.DOTALL)

with open(csv_file, "a") as f:
    for match in matches:
        chunk = int(match[0])
        if chunk not in existing_chunks:
            f.write(f"{chunk},{match[1]},{match[2]},{match[3]}\n")
            existing_chunks.add(chunk)

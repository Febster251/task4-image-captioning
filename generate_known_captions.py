import json
import pandas as pd
from src.preprocessing import grouping_captions_by_image

# Read captions.txt manually (avoids needing the full Images/ folder locally)
with open("data/captions.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

rows = []
for line in lines[1:]:
    Images, Captions = line.strip().split(",", 1)
    rows.append({"Images": Images, "Captions": Captions})

df = pd.DataFrame(rows)
grouped = grouping_captions_by_image(df)

with open("models/known_captions.json", "w", encoding="utf-8") as f:
    json.dump(grouped, f)

print(f"Saved known_captions.json with {len(grouped)} images")
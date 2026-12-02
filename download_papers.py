import urllib.request
from pathlib import Path

PAPERS = {
    "rag_original.pdf": "https://arxiv.org/pdf/2005.11401",
    "rag_survey.pdf": "https://arxiv.org/pdf/2312.10997",
    "ragas.pdf": "https://arxiv.org/pdf/2309.15217",
    "ares.pdf": "https://arxiv.org/pdf/2311.09476",
    "llm_as_judge.pdf": "https://arxiv.org/pdf/2306.05685",
}

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

for filename, url in PAPERS.items():
    target = data_dir / filename
    if target.exists():
        print(f"Skipping {filename} (already downloaded)")
        continue
    print(f"Downloading {filename}...")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        target.write_bytes(response.read())

print("Done. Files in data/:", [f.name for f in data_dir.glob("*.pdf")])

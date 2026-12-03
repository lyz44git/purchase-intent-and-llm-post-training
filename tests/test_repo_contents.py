"""The repository holds code, plans and aggregate results only: no data files, no identifiers, no large files."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "tmp", "data_raw", "__pycache__", ".pytest_cache"}
DATA_SUFFIXES = {".parquet", ".npz", ".npy", ".pt", ".safetensors", ".bin", ".pkl", ".feather", ".gz", ".zip"}
ID_KEYS = {"doc", "doc_id", "question_id", "visitor", "visitorid", "itemid", "title", "text", "samples", "greedy"}


def files():
    for p in REPO.rglob("*"):
        if p.is_file() and not (set(p.relative_to(REPO).parts) & SKIP):
            yield p


def keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from keys(v)
    elif isinstance(x, list):
        for v in x:
            yield from keys(v)


def test_no_data_files_and_no_large_files():
    for p in files():
        assert p.suffix not in DATA_SUFFIXES, p
        assert p.stat().st_size < 1_000_000, p
    tables = sorted(str(p.relative_to(REPO)) for p in files() if p.suffix == ".csv")
    assert tables == ["design/coder_agreement.csv"]          # ten rows, one per code


def test_result_files_are_aggregates():
    found = sorted(str(p.relative_to(REPO)) for p in (REPO / "results").rglob("*.json"))
    expected = {"results/llm_post_training/output_summary.json", "results/llm_post_training/results.json",
                "results/purchase_intent/capture_curves.json",
                "results/purchase_intent/build_summary.json", "results/purchase_intent/results.json"}
    round2 = {"results/llm_post_training/round2_diagnosis.json", "results/llm_post_training/results_round2.json",
              "results/purchase_intent/results_round2.json"}
    assert expected <= set(found) <= expected | round2
    for rel in found:
        assert not (set(keys(json.load(open(REPO / rel)))) & ID_KEYS), rel


def test_the_agreement_table_has_one_row_per_code():
    lines = (REPO / "design" / "coder_agreement.csv").read_text().strip().splitlines()
    assert len(lines) == 11 and lines[0].startswith("code,n,")

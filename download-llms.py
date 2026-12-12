#!/usr/bin/env python3
"""Calypse: choose which models to archive, and refresh ones that changed.

Hugging Face publishes models under task categories. That catalog is larger
than this disk, so this script lists it and downloads only the rows you
select. It opens on the most-downloaded text-generation models. Press f to
turn categories on or off. Press o for a sort menu: downloads, published
training FLOPs, the security models published by their labs, or the finance
checkpoints with a published card. Models with no published FLOP figure stay
on the downloads list.

On startup it compares each saved model with the commit now on the Hub.
A different commit means the author changed the repo. Downloading that row
again fetches the files that changed and leaves the matching files in place.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

ENDPOINT = "https://huggingface.co"
PAGE_SIZE = 15
NEW_PAGE_LIMIT = 8
CONFIG_PATH = Path.home() / "llm-archive" / "config.json"
EPOCH_URL = "https://epoch.ai/data/all_ai_models.csv"
EPOCH_CSV_PATH = CONFIG_PATH.parent / "epoch-models.csv"
FLOPS_INDEX_PATH = CONFIG_PATH.parent / "flops-index.json"
EPOCH_MAX_AGE_S = 7 * 24 * 3600
FLOPS_INDEX_VERSION = 1
SUPPORT_SUFFIXES = {".json", ".txt", ".md", ".model", ".jinja"}
SKIP_DIRS = ("onnx/", "metal/", "original/", "flax/", "tf/", "rust/")
RESERVE_BYTES = 40 * 1024**3
# Original checkpoints only. The name prefix is the lab's model line.
SECURITY_LINES = (
    ("fdtn-ai", ("Foundation-Sec-", "antares-")),
    ("Blackfrost-AI", ("CYBER-FROST-", "Cyber-Frost-", "RED-SNOW-")),
    ("trendmicro-ailab", ("Llama-Primus-",)),
    ("DeepHat", ("DeepHat-",)),
    ("WhiteRabbitNeo", ("WhiteRabbitNeo-", "Llama-3-WhiteRabbitNeo-", "Llama-3.1-WhiteRabbitNeo-")),
    ("segolilylabs", ("Lily-Cybersecurity-",)),
    ("clouditera", ("secgpt", "SecGPT")),
)
# Evidence order for reverse engineering and fuzzing. Download count is not used.
# More specific prefixes come first. A new name on a known line sorts after the
# named checkpoints of that line.
SECURITY_ORDER = (
    ("Blackfrost-AI/CYBER-FROST-", 10, ("Blackfrost-AI/CYBER-FROST-3.8-BF16",)),
    ("Blackfrost-AI/Cyber-Frost-", 20, ("Blackfrost-AI/Cyber-Frost-35B",)),
    ("DeepHat/DeepHat-", 30, ("DeepHat/DeepHat-V1-7B",)),
    (
        "WhiteRabbitNeo/WhiteRabbitNeo-2.5-Qwen-",
        40,
        ("WhiteRabbitNeo/WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B",),
    ),
    ("Blackfrost-AI/RED-SNOW-", 50, ("Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16",)),
    (
        "WhiteRabbitNeo/",
        60,
        (
            "WhiteRabbitNeo/Llama-3.1-WhiteRabbitNeo-2-70B",
            "WhiteRabbitNeo/Llama-3.1-WhiteRabbitNeo-2-8B",
            "WhiteRabbitNeo/Llama-3-WhiteRabbitNeo-8B-v2.0",
            "WhiteRabbitNeo/WhiteRabbitNeo-33B-v1.5",
            "WhiteRabbitNeo/WhiteRabbitNeo-33B-v1",
            "WhiteRabbitNeo/WhiteRabbitNeo-13B-v1",
            "WhiteRabbitNeo/WhiteRabbitNeo-7B-v1.5a",
        ),
    ),
    (
        "fdtn-ai/Foundation-Sec-",
        70,
        (
            "fdtn-ai/Foundation-Sec-8B-Reasoning",
            "fdtn-ai/Foundation-Sec-1.1-8B-Instruct",
            "fdtn-ai/Foundation-Sec-8B-Instruct",
            "fdtn-ai/Foundation-Sec-8B",
        ),
    ),
    (
        "trendmicro-ailab/Llama-Primus-",
        80,
        (
            "trendmicro-ailab/Llama-Primus-Reasoning",
            "trendmicro-ailab/Llama-Primus-Merged",
            "trendmicro-ailab/Llama-Primus-Base",
        ),
    ),
    ("segolilylabs/Lily-Cybersecurity-", 90, ("segolilylabs/Lily-Cybersecurity-7B-v0.2",)),
    (
        "clouditera/",
        100,
        (
            "clouditera/secgpt",
            "clouditera/SecGPT-14B",
            "clouditera/SecGPT-7B",
            "clouditera/SecGPT-1.5B",
            "clouditera/secgpt-mini",
        ),
    ),
    ("fdtn-ai/antares-", 110, ("fdtn-ai/antares-1b", "fdtn-ai/antares-350m")),
)
SECURITY_BASIS = {
    10: "fuzz result",
    20: "code result",
    30: "coder tune",
    40: "coder tune",
    50: "card only",
    60: "earlier tune",
    70: "exam model",
    80: "exam model",
    90: "exam model",
    100: "exam model",
    110: "source files",
}
DERIVED_MARKERS = (
    "gguf",
    "fp8",
    "nvfp4",
    "fp4",
    "awq",
    "gptq",
    "exl3",
    "mlx",
    "q2_",
    "q3_",
    "q4_",
    "q5_",
    "q6_",
    "q8_",
    "iq1_",
    "iq2_",
    "iq3_",
    "iq4_",
    "dflash",
    "abliterat",
)
SKIP_HF_ORGS = {
    "blog",
    "spaces",
    "datasets",
    "docs",
    "models",
    "organizations",
    "posts",
    "collections",
    "chat",
    "huggingface",
}
_REPO_URL = re.compile(
    r"https?://(?:www\.)?huggingface\.co/"
    r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)"
    r"(?:/(blob|tree|resolve|discussions|commit|raw))?",
    re.I,
)
_PAREN = re.compile(r"\(([^)]*)\)")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_MONTH = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\b",
    re.I,
)
_SIZE = re.compile(r"\d+(?:\.\d+)?\s*[BMKT]", re.I)
_EXTRA_TOKENS = {"base", "chat", "it", "preview", "hf"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path.home() / "llm-archive" / "models",
        help="one folder per model is created here",
    )
    parser.add_argument("--workers", type=int, default=4, help="parallel file downloads")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="compare saved models with the Hub, then exit",
    )
    return parser.parse_args()


def gib(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "size unknown"
    return f"{num_bytes / 1024**3:.2f} GiB"


def folder_name(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def choose_files(siblings) -> list:
    """Keep one weight format plus the tokenizer and config files."""
    files = [item for item in siblings if item.rfilename and item.size]
    support = [
        item
        for item in files
        if Path(item.rfilename).suffix.lower() in SUPPORT_SUFFIXES
        and item.size <= 30 * 1024**2
        and not item.rfilename.startswith(SKIP_DIRS)
    ]
    safetensors = [
        item
        for item in files
        if item.rfilename.endswith(".safetensors") and not item.rfilename.startswith(SKIP_DIRS)
    ]
    if safetensors:
        return support + safetensors

    gguf = [
        item
        for item in files
        if item.rfilename.endswith(".gguf") and "mmproj" not in item.rfilename.lower()
    ]
    if gguf:
        chosen = min(gguf, key=gguf_rank)
        projectors = [
            item
            for item in files
            if item.rfilename.endswith(".gguf") and "mmproj" in item.rfilename.lower()
        ]
        extra = [min(projectors, key=lambda item: item.size)] if projectors else []
        return support + [chosen] + extra

    bins = [item for item in files if item.rfilename.endswith(".bin") and "/" not in item.rfilename]
    return support + bins


def gguf_rank(item) -> tuple:
    name = item.rfilename
    if "Q4_K_M" in name:
        rank = 0
    elif "Q4_K_S" in name:
        rank = 1
    elif "Q5_K_M" in name:
        rank = 2
    elif "Q4" in name:
        rank = 3
    else:
        rank = 9
    return (rank, item.size)


def http_json(url: str) -> tuple[list, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": "llm-archive"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
        return payload, next_link(response.headers.get("Link"))


def next_link(header: str | None) -> str | None:
    if not header:
        return None
    for part in header.split(","):
        if 'rel="next"' not in part:
            continue
        start = part.find("<")
        end = part.find(">")
        if start != -1 and end != -1:
            return part[start + 1 : end]
    return None


def author_models(org: str) -> list[dict]:
    """Every public model from one Hub account, most downloaded first."""
    url = (
        f"{ENDPOINT}/api/models?author={urllib.request.quote(org)}"
        "&sort=downloads&direction=-1&limit=100"
    )
    found: list[dict] = []
    for _ in range(5):
        if not url:
            break
        rows, url = http_json(url)
        found.extend(rows)
        if len(rows) < 100:
            break
    return found


def security_place(repo_id: str) -> tuple[int, int, str]:
    """Sort key from the evidence order. Unknown names on a known line go last in that line."""
    for prefix, family, preferred in SECURITY_ORDER:
        if repo_id.startswith(prefix):
            try:
                index = preferred.index(repo_id)
            except ValueError:
                index = len(preferred)
            return (family, index, repo_id.lower())
    return (1000, 0, repo_id.lower())


def security_basis(repo_id: str) -> str:
    return SECURITY_BASIS.get(security_place(repo_id)[0], "new checkpoint")


def is_security_checkpoint(repo_id: str, prefixes: tuple[str, ...]) -> bool:
    """A lab's own full-weight security checkpoint, not a quant or a copy."""
    name = repo_id.split("/", 1)[1]
    if not any(name.startswith(prefix) for prefix in prefixes):
        return False
    lowered = name.lower()
    return not any(marker in lowered for marker in DERIVED_MARKERS)


# Original finance checkpoints, in evidence order. Not a Hub task label.
# FP8 copies, LoRA adapters, and models with no public weights stay off.
FINANCE_MODELS = (
    ("SUFE-AIFLM-Lab/Fin-R1", "exam result"),
    ("Salesforce/Llama-Fin-8b", "published eval"),
    ("OVHaiLLM/Qwen-Open-Finance-R-8B", "card claim"),
    ("OVHaiLLM/Llama-Open-Finance-8B", "card claim"),
)


# The ten Hub labels with the most models on 2026-12-12, highest first.
# f toggles these. A model carries one label, so Qwen/Qwen4-35B-A3B is
# image-text-to-text and stays hidden until that category is on.
TASKS = (
    ("text-generation", "Text in, text out"),
    ("text-classification", "Label a piece of text"),
    ("text-to-image", "Text in, image out"),
    ("reinforcement-learning", "A trained policy"),
    ("image-text-to-text", "Image and text in, text out"),
    ("automatic-speech-recognition", "Speech in, text out"),
    ("token-classification", "Label words inside text"),
    ("image-classification", "Label an image"),
    ("feature-extraction", "Turn text into vectors"),
    ("sentence-similarity", "Compare two sentences"),
)


def catalog_url(search: str, tag: str) -> str:
    url = (
        f"{ENDPOINT}/api/models?pipeline_tag={urllib.request.quote(tag)}"
        f"&sort=downloads&direction=-1&limit={PAGE_SIZE}"
    )
    if search:
        url += "&search=" + urllib.request.quote(search)
    return url


def newest_url(tag: str) -> str:
    return (
        f"{ENDPOINT}/api/models?pipeline_tag={urllib.request.quote(tag)}"
        f"&sort=createdAt&direction=-1&limit={PAGE_SIZE}"
    )


def clean_model_name(model: str) -> str:
    """Drop date notes. Keep a size that was written in parentheses."""

    def repl(match: re.Match) -> str:
        inner = match.group(1).strip()
        if _YEAR.search(inner) or _MONTH.search(inner):
            return " "
        if _SIZE.fullmatch(inner):
            return " " + re.sub(r"\s+", "", inner)
        return " "

    return re.sub(r"\s+", " ", _PAREN.sub(repl, model)).strip()


def name_tokens(text: str) -> set[str]:
    text = clean_model_name(text)
    text = text.lower().replace("_", " ").replace("/", " ").replace("-", " ")
    return {token for token in text.split() if token}


def model_slug(model: str) -> str | None:
    cleaned = clean_model_name(model)
    if len(name_tokens(cleaned)) < 2:
        return None
    slug = re.sub(r"\s+", "-", cleaned)
    slug = re.sub(r"[^A-Za-z0-9._-]", "", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip("-.")
    if not slug or len(name_tokens(slug)) < 2:
        return None
    return slug


def blob_names_model(model: str, repo_name: str) -> bool:
    """A file inside a repo counts only when that repo is this model."""
    model_tokens = name_tokens(model)
    repo_tokens = name_tokens(repo_name)
    if len(model_tokens) < 2 or not model_tokens <= repo_tokens:
        return False
    for token in repo_tokens - model_tokens:
        if any(character.isdigit() for character in token) or token in _EXTRA_TOKENS:
            continue
        return False
    return True


def training_flop_index(csv_path: Path) -> dict[str, float]:
    """Map a Hub repo id to published training FLOPs.

    The weight files and the Hub API do not store this. Epoch AI compiles the
    figures labs have published. A row is used when its link is that repo, or
    when the Hub organization id plus the model name is the repo id.
    """
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    devs_by_org: dict[str, set[str]] = {}
    for row in rows:
        organization = (row.get("Organization") or "").strip()
        developer = (row.get("Hugging Face developer id") or "").strip()
        if organization and re.fullmatch(r"[A-Za-z0-9_.-]+", developer):
            devs_by_org.setdefault(organization, set()).add(developer)
    unique_dev = {
        organization: next(iter(developers))
        for organization, developers in devs_by_org.items()
        if len(developers) == 1
    }
    best: dict[str, tuple[tuple, float]] = {}

    def consider(repo_id: str, flop: float, quality: int, model: str) -> None:
        repo_name = repo_id.split("/", 1)[1]
        exact = int(name_tokens(model) == name_tokens(repo_name))
        rank = (quality, exact, flop)
        previous = best.get(repo_id)
        if previous is None or rank > previous[0]:
            best[repo_id] = (rank, flop)

    for row in rows:
        raw = (row.get("Training compute (FLOP)") or "").strip()
        if not raw:
            continue
        try:
            flop = float(raw)
        except ValueError:
            continue
        if flop <= 0:
            continue
        domain = (row.get("Domain") or "").lower()
        if domain and "language" not in domain and "multimodal" not in domain:
            continue
        model = row.get("Model") or ""
        linked: list[tuple[str, int]] = []
        for org, repo_name, kind in _REPO_URL.findall(row.get("Link") or ""):
            if org.lower() in SKIP_HF_ORGS:
                continue
            if kind and not blob_names_model(model, repo_name):
                continue
            linked.append((f"{org}/{repo_name}", 2 if kind else 3))
        for repo_id, quality in linked:
            consider(repo_id, flop, quality, model)
        if linked:
            continue
        if not (row.get("Open model weights?") or "").strip().lower().startswith("yes"):
            continue
        developer = (row.get("Hugging Face developer id") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", developer):
            developer = unique_dev.get((row.get("Organization") or "").strip(), "")
        slug = model_slug(model)
        if developer and slug:
            consider(f"{developer}/{slug}", flop, 1, model)
    return {repo_id: flop for repo_id, (_, flop) in best.items()}


def ensure_epoch_csv() -> Path:
    """Save the Epoch table under ~/llm-archive and reuse it for a week."""
    EPOCH_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fresh = (
        EPOCH_CSV_PATH.exists()
        and EPOCH_CSV_PATH.stat().st_size > 100_000
        and time.time() - EPOCH_CSV_PATH.stat().st_mtime < EPOCH_MAX_AGE_S
        and _epoch_header_ok(EPOCH_CSV_PATH)
    )
    if fresh:
        return EPOCH_CSV_PATH
    print("Downloading the Epoch AI training-compute table...")
    request = urllib.request.Request(EPOCH_URL, headers={"User-Agent": "llm-archive"})
    partial = EPOCH_CSV_PATH.with_suffix(".csv.part")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        if not _epoch_header_ok(partial):
            raise RuntimeError("Epoch AI did not return the model table")
    except (OSError, urllib.error.URLError, RuntimeError, TimeoutError):
        partial.unlink(missing_ok=True)
        if EPOCH_CSV_PATH.exists() and _epoch_header_ok(EPOCH_CSV_PATH):
            print("Using the saved training-compute table.")
            return EPOCH_CSV_PATH
        raise
    partial.replace(EPOCH_CSV_PATH)
    return EPOCH_CSV_PATH


def _epoch_header_ok(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            header = handle.readline()
    except OSError:
        return False
    return "Training compute (FLOP)" in header


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    return json.loads(CONFIG_PATH.read_text())


def save_config(config: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")


def free_of(path: Path) -> str:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return gib(shutil.disk_usage(probe).free)
    except OSError:
        return "unavailable"


def location_choices(current: str | None) -> list[Path]:
    """Internal disk plus each mounted volume."""
    folders = [Path.home() / "llm-archive" / "models"]
    root_device = Path("/").stat().st_dev
    volumes = Path("/Volumes")
    if volumes.is_dir():
        for volume in sorted(volumes.iterdir(), key=lambda item: item.name.lower()):
            if volume.name.startswith("."):
                continue
            try:
                if not volume.is_dir() or volume.stat().st_dev == root_device:
                    continue
            except OSError:
                continue
            folders.append(volume / "llm-archive")
    if current:
        chosen = Path(current)
        if chosen not in folders:
            folders.insert(0, chosen)
    return folders


def ask_dest(config: dict) -> Path:
    """Pick a save folder from the volumes that are mounted right now."""
    current = config.get("dest")
    folders = location_choices(current)
    print()
    print("Where should the models be saved?")
    for index, folder in enumerate(folders, 1):
        print(f"  {index}. {folder}    {free_of(folder)} free")
    print("  t. Type a path")
    if current:
        print(f"Press Enter to keep {current}")
    else:
        print("Press Enter for 1.")
    while True:
        choice = input("Location> ").strip()
        if choice == "" and current:
            return Path(current)
        if choice == "" and folders:
            return folders[0]
        if choice.lower() == "t":
            typed = input("Path> ").strip()
            if not typed:
                print("Enter a path, or a number from the list.")
                continue
            return Path(typed).expanduser()
        if choice.isdigit() and 1 <= int(choice) <= len(folders):
            return folders[int(choice) - 1]
        print("Enter a number, t, or press Enter.")


class Archive:
    def __init__(self, dest: Path, workers: int) -> None:
        self.dest = dest
        self.workers = workers
        self.api = HfApi(endpoint=ENDPOINT)
        self.dest.mkdir(parents=True, exist_ok=True)
        self.manifest_path = dest / "manifest.json"
        self.cache_path = dest / "size-cache.json"
        self.manifest = self._load(self.manifest_path, {})
        self.size_cache = self._load(self.cache_path, {})
        self.selected: set[str] = set()
        self.pages: list[list[dict]] = []
        self.streams: dict[str, dict] = {}
        self.page_index = 0
        self.search = ""
        self.mode = "popular"
        self.order = "downloads"
        self.fresh: list[dict] = []
        self.flops: dict[str, float] | None = None
        self.flop_catalog: list[dict] = []
        self.security_catalog: list[dict] | None = None
        self.finance_catalog: list[dict] | None = None
        self.config = load_config()
        self.pipeline_tags = self._saved_tags()

    def _saved_tags(self) -> set[str]:
        """Categories remembered from the last f menu. text-generation if none."""
        known = {tag for tag, _meaning in TASKS}
        saved = self.config.get("pipeline_tags")
        if not isinstance(saved, list):
            return {"text-generation"}
        chosen = {tag for tag in saved if isinstance(tag, str) and tag in known}
        return chosen or {"text-generation"}

    def _load(self, path: Path, fallback):
        if not path.exists():
            return fallback
        return json.loads(path.read_text())

    def save_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2) + "\n")

    def save_cache(self) -> None:
        self.cache_path.write_text(json.dumps(self.size_cache, indent=2) + "\n")

    def use_dest(self, dest: Path) -> None:
        self.dest = dest.expanduser().resolve()
        self.dest.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dest / "manifest.json"
        self.cache_path = self.dest / "size-cache.json"
        self.manifest = self._load(self.manifest_path, {})
        self.size_cache = self._load(self.cache_path, {})
        self.selected.clear()
        self.config["dest"] = str(self.dest)
        save_config(self.config)

    def check_updates(self) -> list[str]:
        """Return repo ids whose saved commit no longer matches the Hub."""
        changed = []
        if not self.manifest:
            print("No archived models yet.")
            return changed
        print(f"Checking {len(self.manifest)} archived model(s) for changes...")

        def lookup(repo_id: str) -> tuple[str, str | None, str | None]:
            try:
                info = self.api.model_info(repo_id)
            except HfHubHTTPError as error:
                return repo_id, None, str(error)
            return repo_id, info.sha, None

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(pool.map(lookup, list(self.manifest)))
        for repo_id, sha, error in results:
            record = self.manifest[repo_id]
            record.pop("remote_error", None)
            if error or not sha:
                record["remote_error"] = error or "no commit returned"
                print(f"  {repo_id}: could not check ({record['remote_error']})")
                continue
            record["remote_sha"] = sha
            if sha != record.get("revision"):
                changed.append(repo_id)
                self.size_cache.pop(repo_id, None)
                print(f"  {repo_id}: changed")
                print(f"    saved   {record.get('revision')}")
                print(f"    current {sha}")
            else:
                print(f"  {repo_id}: current")
        self.save_manifest()
        if changed:
            print(f"{len(changed)} model(s) have an update.")
        else:
            print("Every archived model matches the Hub.")
        return changed

    def find_fresh(self) -> list[dict]:
        """Models created since the last time the new-model list was reviewed."""
        checked = self.config.get("catalog_checked_at")
        if not checked:
            self.config["catalog_checked_at"] = datetime.now(timezone.utc).isoformat()
            save_config(self.config)
            print("Watching for models in the selected categories added after this launch.")
            print("Press w in the menu the next time you want to see them.")
            self.fresh = []
            return []
        cutoff = datetime.fromisoformat(checked)
        found = []
        seen: set[str] = set()
        for tag in sorted(self.pipeline_tags):
            url = newest_url(tag)
            for _ in range(NEW_PAGE_LIMIT):
                rows, nxt = http_json(url)
                stop = False
                for row in rows:
                    created = row.get("createdAt")
                    if not created:
                        continue
                    when = datetime.fromisoformat(created.replace("Z", "+00:00"))
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=timezone.utc)
                    if when <= cutoff:
                        stop = True
                        break
                    if row["id"] not in self.manifest and row["id"] not in seen:
                        seen.add(row["id"])
                        found.append(row)
                if stop or not nxt:
                    break
                url = nxt
        found.sort(key=lambda row: row.get("createdAt") or "", reverse=True)
        self.fresh = found
        return found

    def mark_catalog_seen(self) -> None:
        self.config["catalog_checked_at"] = datetime.now(timezone.utc).isoformat()
        save_config(self.config)
        self.fresh = []

    def prepare_flops(self) -> bool:
        """Load published training FLOPs and keep repos that are text models."""
        if self.flops is not None:
            return bool(self.flop_catalog)
        try:
            csv_path = ensure_epoch_csv()
        except (OSError, urllib.error.URLError, RuntimeError, TimeoutError) as error:
            input(f"Could not load training-compute figures: {error}. Press Enter.")
            return False
        candidates = training_flop_index(csv_path)
        if not candidates:
            input("The training-compute table had no matching models. Press Enter.")
            return False
        try:
            verified = self._verified_flops(csv_path, candidates)
        except TimeoutError as error:
            input(f"Could not load training-compute figures: {error}. Press Enter.")
            return False
        if not verified:
            input("No published figure matched a text model on the Hub. Press Enter.")
            return False
        self.flops = verified
        self.flop_catalog = [
            {"id": repo_id}
            for repo_id, _flop in sorted(verified.items(), key=lambda item: (-item[1], item[0].lower()))
        ]
        return True

    def _verified_flops(self, csv_path: Path, candidates: dict[str, float]) -> dict[str, float]:
        identity = {
            "version": FLOPS_INDEX_VERSION,
            "csv_mtime_ns": csv_path.stat().st_mtime_ns,
            "csv_size": csv_path.stat().st_size,
        }
        try:
            cache = self._load(FLOPS_INDEX_PATH, {})
        except json.JSONDecodeError:
            cache = {}
        if not isinstance(cache, dict):
            cache = {}
        cached_flops = cache.get("flops") if cache.get("version") == identity["version"] else None
        cached_rejected = cache.get("rejected") if cached_flops is not None else None
        same_csv = (
            cached_flops is not None
            and cache.get("csv_mtime_ns") == identity["csv_mtime_ns"]
            and cache.get("csv_size") == identity["csv_size"]
        )
        known_flops = cached_flops if same_csv else {}
        rejected = set(cached_rejected or ()) if same_csv else set()
        pending = [
            repo_id
            for repo_id in candidates
            if repo_id not in known_flops and repo_id not in rejected
        ]
        if pending:
            print(f"Checking {len(pending)} published figures against the Hub...")
            kept: dict[str, float] = {}
            dropped: list[str] = []
            retries = 0
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = {pool.submit(self._classify_repo, repo_id): repo_id for repo_id in pending}
                done = 0
                for future in as_completed(futures):
                    repo_id = futures[future]
                    verdict = future.result()
                    done += 1
                    if done % 40 == 0 or done == len(pending):
                        print(f"  checked {done} of {len(pending)}")
                    if verdict == "keep":
                        kept[repo_id] = candidates[repo_id]
                    elif verdict == "drop":
                        dropped.append(repo_id)
                    else:
                        retries += 1
            known_flops = {**known_flops, **kept}
            rejected.update(dropped)
            FLOPS_INDEX_PATH.write_text(
                json.dumps(
                    {
                        **identity,
                        "flops": known_flops,
                        "rejected": sorted(rejected),
                    }
                )
                + "\n"
            )
        else:
            print(f"Using saved training-compute figures for {len(known_flops)} model(s).")
        verified = {
            repo_id: flop
            for repo_id, flop in known_flops.items()
            if repo_id in candidates and repo_id not in rejected
        }
        if pending and not verified and retries and not dropped:
            raise TimeoutError("the Hub did not answer")
        return verified

    def _classify_repo(self, repo_id: str) -> str:
        """keep a text model, drop a missing or non-text repo, retry on a blip."""
        try:
            info = self.api.model_info(repo_id)
        except GatedRepoError:
            return "keep"
        except RepositoryNotFoundError:
            return "drop"
        except HfHubHTTPError:
            return "retry"
        tag = info.pipeline_tag or ""
        if tag == "text-generation":
            return "keep"
        return "drop"

    def flop_rows(self) -> list[dict]:
        """Models that have a published figure. Others stay on the downloads list."""
        rows = self.flop_catalog
        if self.flops is not None:
            rows = [row for row in rows if self.flops.get(row["id"]) is not None]
        if not self.search:
            return rows
        needle = self.search.lower()
        return [row for row in rows if needle in row["id"].lower()]

    def prepare_security(self) -> bool:
        """List the original security checkpoints in evidence order."""
        if self.security_catalog is not None:
            return bool(self.security_catalog)
        print("Looking up published security models...")
        found: list[dict] = []
        failures: list[str] = []
        for org, prefixes in SECURITY_LINES:
            try:
                listed = author_models(org)
            except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                failures.append(f"{org}: {error}")
                continue
            for row in listed:
                repo_id = row.get("id") or ""
                if repo_id and is_security_checkpoint(repo_id, prefixes):
                    found.append({"id": repo_id, "basis": security_basis(repo_id)})
        if not found:
            detail = f" {failures[0]}" if failures else ""
            input(f"No published security checkpoints were found.{detail} Press Enter.")
            return False
        found.sort(key=lambda row: security_place(row["id"]))
        self.security_catalog = found
        return True

    def security_rows(self) -> list[dict]:
        rows = self.security_catalog or []
        if not self.search:
            return rows
        needle = self.search.lower()
        return [row for row in rows if needle in row["id"].lower()]

    def prepare_finance(self) -> bool:
        """List the original finance checkpoints in evidence order."""
        if self.finance_catalog is not None:
            return bool(self.finance_catalog)
        print("Looking up published finance models...")
        found: list[dict] = []
        failures: list[str] = []
        for repo_id, basis in FINANCE_MODELS:
            try:
                self.api.model_info(repo_id)
            except GatedRepoError:
                pass
            except RepositoryNotFoundError:
                failures.append(repo_id)
                continue
            except (HfHubHTTPError, OSError) as error:
                failures.append(f"{repo_id}: {error}")
                continue
            found.append({"id": repo_id, "basis": basis})
        if not found:
            detail = f" {failures[0]}" if failures else ""
            input(f"No published finance checkpoints were found.{detail} Press Enter.")
            return False
        self.finance_catalog = found
        return True

    def finance_rows(self) -> list[dict]:
        rows = self.finance_catalog or []
        if not self.search:
            return rows
        needle = self.search.lower()
        return [row for row in rows if needle in row["id"].lower()]

    def local_catalog(self) -> list[dict] | None:
        if self.mode == "new":
            return self.fresh_rows()
        if self.order == "flops":
            return self.flop_rows()
        if self.order == "security":
            return self.security_rows()
        if self.order == "finance":
            return self.finance_rows()
        return None

    def choose_sort(self) -> None:
        """Show the lists and switch to the one the user picks."""
        names = {
            "downloads": "downloads",
            "flops": "training FLOPs",
            "security": "security models",
            "finance": "finance models",
        }
        current = "the new-model list" if self.mode == "new" else names[self.order]
        sys.stdout.write("\033[2J\033[H")
        print("Which list?")
        print("  1. Downloads")
        print("     Most-downloaded public text models on the Hub.")
        print("  2. Training FLOPs")
        print("     Epoch AI's published training-compute figures. A model with no")
        print("     published figure is left off this list.")
        print("  3. Security models")
        print("     Original checkpoints ordered by the published evidence for")
        print("     reverse engineering and fuzzing. Download count is not the order.")
        print("     A quant, a GGUF, or an abliterated repo is left off.")
        print("  4. Finance models")
        print("     Original checkpoints ordered by the published evidence for")
        print("     financial text. Download count is not the order. An FP8 copy")
        print("     or a LoRA adapter is left off.")
        print(f"Current: {current}")
        print("Press Enter to keep this list.")
        while True:
            choice = input("Sort> ").strip()
            if choice == "":
                return
            if choice == "1":
                if self.mode == "popular" and self.order == "downloads":
                    return
                self.show_downloads()
                return
            if choice == "2":
                if not self.prepare_flops():
                    return
                if self.mode == "popular" and self.order == "flops":
                    return
                self.mode = "popular"
                self.order = "flops"
                self.page_index = 0
                self.search = ""
                self.fill_sizes(self.visible_rows())
                return
            if choice == "3":
                if not self.prepare_security():
                    return
                if self.mode == "popular" and self.order == "security":
                    return
                self.mode = "popular"
                self.order = "security"
                self.page_index = 0
                self.search = ""
                self.fill_sizes(self.visible_rows())
                return
            if choice == "4":
                if not self.prepare_finance():
                    return
                if self.mode == "popular" and self.order == "finance":
                    return
                self.mode = "popular"
                self.order = "finance"
                self.page_index = 0
                self.search = ""
                self.fill_sizes(self.visible_rows())
                return
            print("Enter 1, 2, 3, 4, or press Enter.")

    def show_downloads(self) -> None:
        self.mode = "popular"
        self.order = "downloads"
        self.page_index = 0
        self.search = ""
        self.reset_streams()
        self.ensure_page()

    def reset_streams(self) -> None:
        """Start the downloads list over for the categories that are on."""
        self.pages = []
        self.streams = {
            tag: {"url": catalog_url(self.search, tag), "queue": []}
            for tag in sorted(self.pipeline_tags)
        }

    def _next_download_row(self) -> dict | None:
        """The next model across the enabled categories, most downloaded first."""
        for state in self.streams.values():
            if state["queue"] or not state["url"]:
                continue
            rows, nxt = http_json(state["url"])
            state["queue"].extend(rows)
            state["url"] = nxt
        best_tag = None
        best_count = -1
        for tag, state in self.streams.items():
            if not state["queue"]:
                continue
            count = int(state["queue"][0].get("downloads") or 0)
            if count > best_count:
                best_tag = tag
                best_count = count
        if best_tag is None:
            return None
        return self.streams[best_tag]["queue"].pop(0)

    def ensure_page(self) -> None:
        if not self.streams:
            self.reset_streams()
        while len(self.pages) <= self.page_index:
            page = []
            for _ in range(PAGE_SIZE):
                row = self._next_download_row()
                if row is None:
                    break
                page.append(row)
            if not page:
                return
            self.pages.append(page)
            if len(page) < PAGE_SIZE:
                return
        self.fill_sizes(self.pages[self.page_index])

    def _print_categories(self, enabled: set[str]) -> None:
        sys.stdout.write("\033[2J\033[H")
        print("Which categories should the downloads list include?")
        print("The 10 labels with the most models. Each model has one label.")
        print("Qwen/Qwen4-35B-A3B is image-text-to-text. The security list is unchanged.")
        print()
        for number, (tag, meaning) in enumerate(TASKS, 1):
            mark = "x" if tag in enabled else " "
            print(f" [{mark}] {number:2}  {tag:<28} {meaning}")
        print()
        print("1,3,5-7 toggle    a all    c none")
        print("Press Enter to use the marked categories.")

    def choose_categories(self) -> None:
        """Turn Hub task categories on or off. The downloads list and w use them."""
        enabled = set(self.pipeline_tags)
        self._print_categories(enabled)
        while True:
            choice = input("Categories> ").strip()
            if choice == "":
                if not enabled:
                    print("Turn on at least one category.")
                    continue
                changed = enabled != self.pipeline_tags
                self.pipeline_tags = enabled
                self.config["pipeline_tags"] = sorted(enabled)
                save_config(self.config)
                if changed and self.mode == "popular" and self.order == "downloads":
                    self.page_index = 0
                    self.reset_streams()
                    self.ensure_page()
                return
            if choice == "a":
                enabled = {tag for tag, _meaning in TASKS}
            elif choice == "c":
                enabled = set()
            else:
                try:
                    picks = set()
                    for part in choice.split(","):
                        part = part.strip()
                        if not part:
                            continue
                        if "-" in part:
                            start_s, end_s = part.split("-", 1)
                            picks.update(range(int(start_s), int(end_s) + 1))
                        else:
                            picks.add(int(part))
                except ValueError:
                    print("Use numbers like 1,8 or press Enter.")
                    continue
                for pick in picks:
                    if pick < 1 or pick > len(TASKS):
                        print(f"No category {pick}")
                        continue
                    tag = TASKS[pick - 1][0]
                    if tag in enabled:
                        enabled.remove(tag)
                    else:
                        enabled.add(tag)
            self._print_categories(enabled)

    def fill_sizes(self, rows: list[dict]) -> None:
        missing = [row["id"] for row in rows if row["id"] not in self.size_cache]
        if not missing:
            return
        print(f"Looking up file sizes for {len(missing)} model(s)...")

        def plan(repo_id: str) -> tuple[str, dict]:
            try:
                info = self.api.model_info(repo_id, files_metadata=True)
            except GatedRepoError as error:
                return repo_id, {
                    "revision": None,
                    "bytes": None,
                    "files": [],
                    "gated": True,
                    "error": str(error),
                }
            except HfHubHTTPError as error:
                # A busy Hub answer is not a fact about the model. Leave it
                # uncached so the next page can try again.
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status in (429, 500, 502, 503, 504) or status is None:
                    return repo_id, None
                return repo_id, {
                    "revision": None,
                    "bytes": None,
                    "files": [],
                    "gated": False,
                    "error": str(error),
                }
            files = choose_files(info.siblings or [])
            return repo_id, {
                "revision": info.sha,
                "bytes": sum(item.size or 0 for item in files),
                "files": [item.rfilename for item in files],
                "gated": bool(info.gated),
            }

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for repo_id, planned in pool.map(plan, missing):
                if planned is None:
                    continue
                self.size_cache[repo_id] = planned
        self.save_cache()

    def status(self, repo_id: str) -> str:
        record = self.manifest.get(repo_id)
        if not record:
            return " "
        if record.get("remote_error"):
            return "check failed"
        remote = record.get("remote_sha")
        if remote and remote != record.get("revision"):
            return "update"
        return "saved"

    def fresh_rows(self) -> list[dict]:
        if not self.search:
            return self.fresh
        needle = self.search.lower()
        return [row for row in self.fresh if needle in row["id"].lower()]

    def visible_rows(self) -> list[dict]:
        local = self.local_catalog()
        if local is not None:
            start = self.page_index * PAGE_SIZE
            return local[start : start + PAGE_SIZE]
        if self.page_index < len(self.pages):
            return self.pages[self.page_index]
        return []

    def draw(self) -> None:
        rows = self.visible_rows()
        free = shutil.disk_usage(self.dest).free
        sys.stdout.write("\033[2J\033[H")
        query = f' matching "{self.search}"' if self.search else ""
        if self.mode == "new":
            title = "New models since the last review. b marks the rest as seen"
            shown = self.fresh_rows()
            page_count = max(1, (len(shown) + PAGE_SIZE - 1) // PAGE_SIZE)
            page_label = f"page {self.page_index + 1}/{page_count}"
        elif self.order == "flops":
            title = "Published training compute, highest first"
            shown = self.flop_rows()
            page_count = max(1, (len(shown) + PAGE_SIZE - 1) // PAGE_SIZE)
            page_label = f"page {self.page_index + 1}/{page_count}"
        elif self.order == "security":
            title = "Security models, by evidence for reversing and fuzzing"
            shown = self.security_rows()
            page_count = max(1, (len(shown) + PAGE_SIZE - 1) // PAGE_SIZE)
            page_label = f"page {self.page_index + 1}/{page_count}"
        elif self.order == "finance":
            title = "Finance models, by evidence for financial text"
            shown = self.finance_rows()
            page_count = max(1, (len(shown) + PAGE_SIZE - 1) // PAGE_SIZE)
            page_label = f"page {self.page_index + 1}/{page_count}"
        else:
            names = [tag for tag, _meaning in TASKS if tag in self.pipeline_tags]
            if len(names) <= 3:
                listed = ", ".join(names)
            else:
                listed = ", ".join(names[:2]) + f", and {len(names) - 2} more"
            title = f"Most-downloaded models in {listed}"
            page_label = f"page {self.page_index + 1}"
        print(f"Calypse   {self.dest}")
        print(f"Free space {gib(free)}   {page_label}{query}")
        print(f"{title}. Select rows, then d to download.")
        if self.order == "security" and self.mode != "new":
            print("Fuzz and code results, then coder tunes, then a card that names the work,")
            print("then exam models, then source-file models. Download count is not the order.")
            print("Quants, GGUF, and abliterated repos are left off.")
        elif self.order == "finance" and self.mode != "new":
            print("Filings, news, and finance exams. Not a price or trading model.")
            print("Download count is not the order. FP8 copies and adapters stay off.")
        elif self.order == "flops" and self.mode != "new":
            print("Epoch AI figures. Models with no published figure stay on the downloads list.")
        print()
        if not rows:
            print("  No models on this page.")
        for offset, row in enumerate(rows, 1):
            repo_id = row["id"]
            mark = "x" if repo_id in self.selected else " "
            planned = self.size_cache.get(repo_id, {})
            state = "gated" if planned.get("gated") and self.status(repo_id) == " " else self.status(repo_id)
            if self.mode == "new" and state == " ":
                state = "new"
            label = f"{state:<12}" if state != " " else " " * 12
            extra = ""
            if self.order in ("security", "finance") and self.mode != "new":
                extra = f"  {row.get('basis', ''):<14}"
            elif self.order == "flops" and self.mode != "new" and self.flops is not None:
                extra = f"  {self.flops[repo_id]:.2e}"
            print(f" [{mark}] {offset:2}  {label}  {gib(planned.get('bytes')):>12}{extra}  {repo_id}")
        print()
        print("1,3,5-7 toggle    a page    c clear    n/p page    /text search")
        print("d download        u update saved models    w new models    o sort menu")
        print("f categories      v save location   b main list    q quit")

    def toggle(self, spec: str) -> None:
        rows = self.visible_rows()
        picks = set()
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                start, end = int(start_s), int(end_s)
                picks.update(range(start, end + 1))
            else:
                picks.add(int(part))
        for number in picks:
            if number < 1 or number > len(rows):
                print(f"No row {number}")
                continue
            repo_id = rows[number - 1]["id"]
            if repo_id in self.selected:
                self.selected.remove(repo_id)
            else:
                self.selected.add(repo_id)

    def download(self, repo_ids: list[str]) -> None:
        plans = []
        for repo_id in repo_ids:
            if repo_id not in self.size_cache:
                self.fill_sizes([{"id": repo_id}])
            planned = self.size_cache.get(repo_id) or {}
            if planned.get("error") or (planned.get("gated") and not planned.get("files")):
                print(f"Skipping {repo_id}: {planned.get('error') or 'gated, license not accepted'}")
                continue
            if not planned.get("files"):
                print(f"Skipping {repo_id}: no weight file found")
                continue
            plans.append((repo_id, planned))
        if not plans:
            return
        total = sum(item["bytes"] for _, item in plans)
        free = shutil.disk_usage(self.dest).free
        print()
        for repo_id, planned in plans:
            note = "update, changed files only" if self.status(repo_id) == "update" else "new"
            flop_note = ""
            if self.flops and self.flops.get(repo_id):
                flop_note = f"  {self.flops[repo_id]:.2e} FLOP"
            print(f"  {repo_id}  {gib(planned['bytes'])}  {note}{flop_note}")
        print(f"Total {gib(total)}   free {gib(free)}")
        if total + RESERVE_BYTES > free:
            print(f"Refusing: that would leave less than {gib(RESERVE_BYTES)} free.")
            return
        answer = input("Download these? [y/N] ").strip().lower()
        if answer != "y":
            print("Cancelled.")
            return
        for repo_id, planned in plans:
            target = self.dest / folder_name(repo_id)
            print(f"\n{repo_id}")
            try:
                snapshot_download(
                    repo_id,
                    revision=planned["revision"],
                    local_dir=target,
                    allow_patterns=planned["files"],
                    max_workers=self.workers,
                    endpoint=ENDPOINT,
                )
            except GatedRepoError:
                print("  Gated. Accept the license in a browser, then run: hf auth login")
                continue
            except HfHubHTTPError as error:
                print(f"  Failed: {error}")
                continue
            self.prune(target, planned["files"])
            self.manifest[repo_id] = {
                "revision": planned["revision"],
                "remote_sha": planned["revision"],
                "bytes": planned["bytes"],
                "files": planned["files"],
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            self.save_manifest()
            print(f"  saved {gib(planned['bytes'])}")

    def prune(self, target: Path, keep: list[str]) -> None:
        keep_set = set(keep)
        for path in target.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(target).as_posix()
            if relative.startswith(".cache/") or relative in keep_set:
                continue
            path.unlink()

    def updates(self) -> list[str]:
        return [
            repo_id
            for repo_id, record in self.manifest.items()
            if record.get("remote_sha") and record.get("remote_sha") != record.get("revision")
        ]

    def loop(self) -> None:
        self.ensure_page()
        while True:
            self.draw()
            try:
                command = input("> ").strip()
            except EOFError:
                print()
                return
            if not command:
                continue
            if command == "q":
                return
            if command == "n":
                pool = self.local_catalog()
                if pool is not None:
                    if (self.page_index + 1) * PAGE_SIZE < len(pool):
                        self.page_index += 1
                        self.fill_sizes(self.visible_rows())
                    else:
                        input("No further page. Press Enter.")
                elif self.pages and (
                    self.page_index + 1 < len(self.pages)
                    or len(self.pages[-1]) == PAGE_SIZE
                ):
                    self.page_index += 1
                    before = len(self.pages)
                    self.ensure_page()
                    if self.page_index >= len(self.pages):
                        self.page_index = max(0, before - 1)
                        input("No further page. Press Enter.")
                else:
                    input("No further page. Press Enter.")
                continue
            if command == "p":
                self.page_index = max(0, self.page_index - 1)
                continue
            if command == "a":
                for row in self.visible_rows():
                    self.selected.add(row["id"])
                continue
            if command == "v":
                chosen = ask_dest(self.config)
                self.use_dest(chosen)
                print(f"Saving to {self.dest}")
                self.check_updates()
                input("Press Enter to return to the menu.")
                continue
            if command == "w":
                print("Looking for models added since the last review...")
                found = self.find_fresh()
                self.mode = "new"
                self.page_index = 0
                self.search = ""
                if found:
                    self.fill_sizes(self.visible_rows())
                else:
                    input("No new models in the selected categories. Press Enter.")
                    self.mode = "popular"
                continue
            if command == "b":
                if self.mode == "new":
                    self.mark_catalog_seen()
                    print("Marked this new-model list as seen.")
                self.show_downloads()
                continue
            if command == "o":
                self.choose_sort()
                continue
            if command == "f":
                self.choose_categories()
                continue
            if command == "c":
                self.selected.clear()
                continue
            if command.startswith("/"):
                self.search = command[1:].strip()
                self.page_index = 0
                if self.mode == "popular" and self.order == "downloads":
                    self.reset_streams()
                    self.ensure_page()
                else:
                    self.fill_sizes(self.visible_rows())
                continue
            if command == "d":
                if not self.selected:
                    input("Nothing selected. Press Enter.")
                    continue
                self.download(sorted(self.selected))
                self.selected.clear()
                input("Press Enter to return to the menu.")
                continue
            if command == "u":
                pending = self.updates()
                if not pending:
                    input("No archived model has changed. Press Enter.")
                    continue
                self.download(pending)
                input("Press Enter to return to the menu.")
                continue
            try:
                self.toggle(command)
            except ValueError:
                input("Use row numbers like 1,3,5-7. Press Enter.")


def main() -> int:
    args = parse_args()
    if not args.check_only and not sys.stdin.isatty():
        print("Run this in Terminal so the menu can read your choices.", file=sys.stderr)
        return 2
    config = load_config()
    if args.dest != Path.home() / "llm-archive" / "models":
        dest = args.dest.expanduser().resolve()
    elif config.get("dest"):
        dest = Path(config["dest"])
    elif args.check_only:
        print("No save location yet. Run the script in Terminal and pick one.")
        return 2
    else:
        dest = ask_dest(config)
    archive = Archive(dest, args.workers)
    archive.use_dest(dest)
    archive.check_updates()
    fresh = archive.find_fresh()
    if fresh:
        print(f"{len(fresh)} new model(s) in the selected categories since the last review. Press w to choose any.")
        for row in fresh[:15]:
            print(f"  {row['id']}")
        if len(fresh) > 15:
            print(f"  ... and {len(fresh) - 15} more")
    if args.check_only:
        return 0
    print("In the menu, f chooses categories and o opens the sort menu.")
    input("Press Enter for the menu.")
    archive.loop()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        raise SystemExit(130)

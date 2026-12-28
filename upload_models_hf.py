import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env", override=True)

TOKEN = os.getenv("HF_TOKEN")
if not TOKEN:
    raise RuntimeError("HF_TOKEN tidak ditemukan di file .env")

api = HfApi(token=TOKEN)
username = api.whoami()["name"]

# Ganti nama repo jika diinginkan
REPO_ID = f"{username}/nusarasa-mtl-models"

# 1. Buat repo private (aman jika sudah ada)
api.create_repo(repo_id=REPO_ID, repo_type="model", private=True, exist_ok=True)
print(f"[OK] Repo siap: https://huggingface.co/{REPO_ID} (private)")

# 2. Upload seluruh model (.pt, .joblib, vocab)
models_dir = ROOT_DIR / "artifacts" / "models"
if models_dir.exists():
    print("[UPLOAD] Mengunggah artifacts/models/ ...")
    api.upload_folder(
        folder_path=str(models_dir),
        path_in_repo="models",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Backup trained checkpoints (TF-IDF, BiLSTM, IndoBERT, XLM-R)",
    )

# 3. Upload metrik & label_maps.json agar artefak 100% lengkap
metrics_dir = ROOT_DIR / "artifacts" / "metrics"
if metrics_dir.exists():
    print("[UPLOAD] Mengunggah artifacts/metrics/ ...")
    api.upload_folder(
        folder_path=str(metrics_dir),
        path_in_repo="metrics",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Backup evaluation metrics and histories",
    )

label_maps = ROOT_DIR / "data_mtl" / "label_maps.json"
if label_maps.exists():
    print("[UPLOAD] Mengunggah data_mtl/label_maps.json ...")
    api.upload_file(
        path_or_fileobj=str(label_maps),
        path_in_repo="label_maps.json",
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Backup label_maps.json",
    )

print(f"\n[SELESAI] Semua model & artefak aman di: https://huggingface.co/{REPO_ID}")
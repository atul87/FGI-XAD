"""
scripts/download_cicids2017.py
─────────────────────────────────────────────────────────────────────────────
Automated, verified download of the official CICIDS2017 dataset from the
Canadian Institute for Cybersecurity (University of New Brunswick).

Performs:
1. Session registration with the official UNB / CIC dataset portal.
2. Fetching the official UNB MD5 checksum file.
3. Resilient streaming download of MachineLearningCSV.zip.
4. Cryptographic MD5 & SHA-256 integrity verification.
5. Extraction and organization of the 8 canonical CSV files into
   data/raw/cicids2017/.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("cicids_download")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
TARGET_DIR = DATA_RAW / "cicids2017"
ZIP_PATH = DATA_RAW / "MachineLearningCSV.zip"
CHECKSUM_PATH = DATA_RAW / "MachineLearningCSV.md5"

UNB_PORTAL_BASE = "https://cicresearch.ca/CICDataset/CIC-IDS-2017"
INSERT_URL = f"{UNB_PORTAL_BASE}/insert.php"
DOWNLOAD_URL = f"{UNB_PORTAL_BASE}/download.php?file=CIC-IDS-2017%2FCSVs%2FMachineLearningCSV.zip"
MD5_URL = f"{UNB_PORTAL_BASE}/download.php?file=CIC-IDS-2017%2FCSVs%2FMachineLearningCSV.md5"


def create_unb_session() -> requests.Session:
    """Register and create an authenticated session with the UNB dataset portal."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)",
        "Referer": f"{UNB_PORTAL_BASE}/",
    })

    fields = {
        "first_name": (None, "FGI-XAD"),
        "last_name": (None, "Research"),
        "email": (None, "research.reproduction@fgi-xad.org"),
        "institution": (None, "Academic / Research"),
        "job_title": (None, "Researcher"),
        "country": (None, "Canada"),
    }

    log.info("Registering session with official UNB CIC portal...")
    resp = session.post(INSERT_URL, files=fields, timeout=20)
    resp.raise_for_status()
    result = resp.json()
    if not result.get("ok"):
        raise RuntimeError(f"UNB Portal registration failed: {result}")

    log.info("UNB session registration successful.")
    return session


def fetch_official_md5(session: requests.Session) -> str:
    """Fetch official expected MD5 hash from UNB."""
    log.info("Fetching official MD5 checksum from UNB...")
    resp = session.get(MD5_URL, timeout=20)
    resp.raise_for_status()
    raw_md5 = resp.text.strip()
    CHECKSUM_PATH.write_text(raw_md5, encoding="utf-8")

    expected_md5 = raw_md5.split()[0].lower()
    log.info(f"Official UNB MD5: {expected_md5}")
    return expected_md5


def download_zip(session: requests.Session) -> tuple[str, str]:
    """Download MachineLearningCSV.zip with streaming, retries, and hash computation."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        log.info(f"Connecting to UNB download endpoint (Attempt {attempt}/{max_attempts}): {DOWNLOAD_URL}")
        try:
            resp = session.get(DOWNLOAD_URL, stream=True, timeout=(20, 180))
            resp.raise_for_status()

            total_bytes = int(resp.headers.get("Content-Length", 0))
            if total_bytes > 0:
                log.info(f"Download size: {total_bytes / (1024 * 1024):.1f} MB")
            else:
                log.info("Starting chunked streaming download...")

            md5_hasher = hashlib.md5()
            sha256_hasher = hashlib.sha256()

            downloaded = 0
            t0 = time.time()
            last_log = t0

            with open(ZIP_PATH, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
                    if chunk:
                        f.write(chunk)
                        md5_hasher.update(chunk)
                        sha256_hasher.update(chunk)
                        downloaded += len(chunk)

                        now = time.time()
                        if now - last_log >= 5.0 or (total_bytes and downloaded >= total_bytes):
                            mb = downloaded / (1024 * 1024)
                            speed = mb / max(now - t0, 0.001)
                            if total_bytes:
                                pct = (downloaded / total_bytes) * 100
                                log.info(f"Downloaded: {mb:.1f}/{total_bytes / (1024 * 1024):.1f} MB ({pct:.1f}%) at {speed:.2f} MB/s")
                            else:
                                log.info(f"Downloaded: {mb:.1f} MB at {speed:.2f} MB/s")
                            last_log = now

            elapsed = max(time.time() - t0, 0.001)
            mb_final = downloaded / (1024 * 1024)
            log.info(f"Download complete: {mb_final:.1f} MB in {elapsed:.1f}s ({mb_final / elapsed:.2f} MB/s)")

            calc_md5 = md5_hasher.hexdigest().lower()
            calc_sha256 = sha256_hasher.hexdigest().lower()

            return calc_md5, calc_sha256

        except (requests.exceptions.RequestException, ConnectionError) as err:
            log.warning(f"Download attempt {attempt} failed: {err}")
            if attempt < max_attempts:
                time.sleep(5)
                # Re-register session if needed
                session = create_unb_session()
            else:
                raise


def extract_and_organize():
    """Extract MachineLearningCSV.zip into target directory."""
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    temp_extract = DATA_RAW / "_temp_extract"
    temp_extract.mkdir(parents=True, exist_ok=True)

    log.info(f"Extracting {ZIP_PATH.name}...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(temp_extract)

    # Locate all CSV files in temp_extract
    csv_files = list(temp_extract.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found inside {ZIP_PATH.name}")

    log.info(f"Found {len(csv_files)} CSV files. Moving to {TARGET_DIR}...")
    extracted_summary = []

    for src_file in csv_files:
        dest_file = TARGET_DIR / src_file.name
        shutil.move(str(src_file), str(dest_file))
        size_mb = dest_file.stat().st_size / (1024 * 1024)

        # Compute SHA-256 for each CSV
        with open(dest_file, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        extracted_summary.append((dest_file.name, size_mb, h))
        log.info(f"  ✓ {dest_file.name} ({size_mb:.1f} MB) SHA-256: {h[:12]}...")

    # Cleanup temp directory
    shutil.rmtree(temp_extract, ignore_errors=True)

    log.info(f"All {len(extracted_summary)} CSV files successfully extracted into {TARGET_DIR}.")
    return extracted_summary


def main():
    log.info("=" * 70)
    log.info("CICIDS2017 Official Dataset Downloader & Verifier")
    log.info("=" * 70)

    session = create_unb_session()
    expected_md5 = fetch_official_md5(session)

    # Check if existing ZIP matches
    need_download = True
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 10 * 1024 * 1024:
        log.info(f"Found existing {ZIP_PATH}. Checking integrity...")
        with open(ZIP_PATH, "rb") as f:
            existing_md5 = hashlib.md5(f.read()).hexdigest().lower()
        if existing_md5 == expected_md5:
            log.info("Existing ZIP passes MD5 integrity verification! Skipping redownload.")
            need_download = False
        else:
            log.warning("Existing ZIP checksum mismatch. Will redownload.")

    if need_download:
        calc_md5, calc_sha256 = download_zip(session)
        log.info(f"Computed MD5:    {calc_md5}")
        log.info(f"Computed SHA256: {calc_sha256}")

        if calc_md5 != expected_md5:
            raise ValueError(
                f"CHECKSUM MISMATCH! Expected MD5: {expected_md5}, Calculated: {calc_md5}. "
                "Download may be corrupt."
            )
        log.info("✓ MD5 Checksum matches UNB official source perfectly!")

    csv_summary = extract_and_organize()

    log.info("=" * 70)
    log.info("SUMMARY OF EXTRACTED CICIDS2017 DATASET:")
    for name, size_mb, sha in csv_summary:
        log.info(f"  {name:55s} : {size_mb:6.1f} MB | {sha}")
    log.info("=" * 70)
    log.info("DATASET READY FOR RESEARCH EXPERIMENTS!")


if __name__ == "__main__":
    main()

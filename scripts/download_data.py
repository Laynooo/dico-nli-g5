"""下載官方 train/dev 資料到 data/。用法：python scripts/download_data.py"""
import _bootstrap  # noqa: F401

from dico.data import download

if __name__ == "__main__":
    download()

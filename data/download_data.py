"""Download and extract CUB-200-2011 (about 1.1 GB) into data/.

Dataset : Wah, Branson, Welinder, Perona, Belongie. "The Caltech-UCSD Birds-200-2011 Dataset". Caltech, 2011.
Page    : https://www.vision.caltech.edu/datasets/cub_200_2011/
File    : https://data.caltech.edu/records/65de6-vp158

Run from the repository root:   python data/download_data.py
"""
import os
import tarfile
import urllib.request

URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    root = os.path.join(DATA_DIR, "CUB_200_2011")
    if os.path.isdir(os.path.join(root, "images")):
        print("Dataset already present:", root)
        return
    archive = os.path.join(DATA_DIR, "CUB_200_2011.tgz")
    if not os.path.exists(archive):
        print("Downloading CUB-200-2011 (~1.1 GB) ...")
        # The server rejects Python's default user agent, so we send a normal one.
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(archive, "wb") as out:
            while chunk := resp.read(1 << 20):   # copy in 1 MB pieces
                out.write(chunk)
    print("Extracting ...")
    with tarfile.open(archive) as tar:
        tar.extractall(DATA_DIR)
    os.remove(archive)  # keep only the extracted images
    print("Done:", root)


if __name__ == "__main__":
    main()

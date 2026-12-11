"""学習・評価用の画像を DnCNN の著者の GitHub(cszn/DnCNN)から data/ に取ってくる

    python -m experiments.download_data

取ってくるもの(グレースケール png):
    data/Train400  学習用 400 枚(180×180)  ← TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400
    data/Set12     評価用 12 枚             ← testsets/Set12
    data/BSD68     評価用 68 枚             ← testsets/BSD68
git の sparse checkout(リポジトリの一部のフォルダだけを取り出す機能)を使うので、git だけあればよい。
すでにあるフォルダは取り直さない。
"""

import argparse
import os
import shutil
import subprocess
import tempfile

REPO = "https://github.com/cszn/DnCNN.git"
FOLDERS = {
    "Train400": "TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400",
    "Set12": "testsets/Set12",
    "BSD68": "testsets/BSD68",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data", help="保存先のフォルダ")
    args = p.parse_args()

    todo = {k: v for k, v in FOLDERS.items() if not os.path.isdir(os.path.join(args.out, k))}
    if not todo:
        print("すべてそろっている:", ", ".join(FOLDERS))
        return

    with tempfile.TemporaryDirectory() as tmp:
        run = lambda *cmd: subprocess.run(cmd, check=True, cwd=tmp)
        # 中身(blob)は必要なフォルダの分だけ取ってくる
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, "dncnn")
        subprocess.run(["git", "sparse-checkout", "set", *todo.values()], check=True,
                       cwd=os.path.join(tmp, "dncnn"))
        for name, src in todo.items():
            dst = os.path.join(args.out, name)
            shutil.copytree(os.path.join(tmp, "dncnn", src), dst)
            print(f"{dst}: {len(os.listdir(dst))} 枚")


if __name__ == "__main__":
    main()

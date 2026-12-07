# L1L1-CSC-ADMM

L1 データ忠実項を持つ畳み込みスパースコーディング(L1-L1 CSC)を ADMM で解き、
インパルスノイズ(salt & pepper)除去を行う。最終的に深層展開(deep unfolding)へ拡張する。

## 問題設定

基本形:

$$
\min_x \ \|Dx - s\|_1 + \lambda \|x\|_1
$$

- $s$ : 観測画像(ノイズ付き)
- $D$ : 辞書フィルタ $d_m$ との畳み込みの和 $Dx = \sum_m d_m * x_m$
- $x$ : 係数マップ $x_m$ の集まり

実装している一般形(`src/admm.py` の `admm_l1l1`):

$$
\min_x \ \|Dx - s\|_1 + \lambda \sum_m w_m \|x_m\|_1 + \frac{\mu}{2} \sum_m g_m \sum_i \|G_i x_m\|_2^2
$$

- $w_m$(`wl1`): マップごとの L1 の重み
- $g_m$(`wgr`): マップごとの勾配ペナルティの重み、$G_i$ は縦・横の差分(巡回境界の前進差分)

低周波成分の扱いは Wohlberg (IVMSP 2016) / SPORCO の `ConvL1L1Grd` と同じ考え方にしている。
辞書の先頭に「中心だけ 1」のインパルスフィルタを置き、そのマップ $x_0$ には L1 をかけず($w_0=0$)、
勾配ペナルティだけをかける($g_0=1$)。$x_0$ は滑らかな成分を、残りの辞書は高周波成分を表す。

### ADMM の分割

補助変数を $z_0 = Dx - s$、$z_1 = x$ とおく。

| 更新 | 内容 |
|---|---|
| $x$ | $(D^\top D + \Lambda)\,x = b$ を周波数領域で解く。各周波数で「対角 + ランク 1」なので Sherman–Morrison で $O(K)$(`solve_x`) |
| $z_0$ | ソフトしきい値 $S_{1/\rho}(Dx - s + u_0)$ |
| $z_1$ | ソフトしきい値 $S_{\lambda w_m/\rho}(x + u_1)$ |
| $u_0, u_1$ | スケーリングした双対変数の更新 |

## 環境構築

Python 3.10 + PyTorch 2.14 で動作確認済み。
現在の研究室 PC では NVIDIA ドライバ(CUDA 11.4 相当)が PyTorch の CUDA 13.0 版に対して古く、**GPU は使われず CPU で実行されている**。
GPU を使うには、ドライバを更新するか、ドライバに合う CUDA 版の PyTorch を入れる。

```bash
# 仮想環境を作る(場所は任意。例では卒研フォルダ直下に置いている)
python3 -m venv .venv
source .venv/bin/activate

# PyTorch は PC ごとの CUDA の有無・バージョンに合わせて個別にインストールする
# https://pytorch.org/get-started/locally/ でコマンドを確認する。例:
pip install torch

# 残りの依存パッケージ
pip install -r requirements.txt
pip install pytest
```

`requirements.txt` には PyTorch と pytest を含めていない(各 PC で個別にインストールする)。
GPU があれば自動で CUDA を使い、なければ CPU で動く。

## 使い方

コマンドはすべて **リポジトリの一番上(`L1L1-CSC-ADMM/`)** で実行する。
`src` をパッケージとして import するため、`python -m` で実行すること。

### テスト

```bash
python -m pytest -q
```

ルートの `conftest.py` があることで `src` が import できるようになっている。
テストは倍精度で行い、次のことを確認している。

- `tests/test_ops.py` : $D$ と $D^\top$ が随伴になっているか、フィルタの中心合わせ、巡回畳み込みとの一致、ソフトしきい値
- `tests/test_admm.py` : `solve_x` が密行列で解いた結果と一致するか、勾配演算子の周波数応答
- `tests/test_admm_l1l1.py` : 目的関数の減少、主残差の収束、双対変数の上界 $\|u_0\|_\infty \le 1/\rho$・$\|u_1\|_\infty \le \lambda/\rho$

### 動作確認(ランダムな問題で ADMM を回す)

```bash
python -m experiments.check_admm
```

### インパルスノイズ除去の実験

```bash
python -m experiments.run_baseline --image data/camera.png --rate 0.3 --lam 2.5 --mu 10
```

| 引数 | 既定値 | 意味 |
|---|---|---|
| `--image` | (必須) | 入力画像(カラーならグレースケールに変換) |
| `--dict` | `dictionaries/G_12x12x36.npy` | 辞書 `(K, h, w)` の `.npy` |
| `--rate` | 0.3 | ノイズを入れる画素の割合 |
| `--lam` | 2.5 | L1 正則化パラメータ $\lambda$ |
| `--mu` | 10.0 | 低周波マップの勾配ペナルティ $\mu$ |
| `--rho` | 10.0 | ADMM のペナルティ $\rho$ |
| `--n_iter` | 200 | 反復回数 |
| `--seed` | 0 | ノイズの乱数の種 |
| `--out` | `results/baseline` | 結果の保存先 |

処理の流れ: ノイズ付加 → 辞書の先頭にインパルスフィルタを追加 → 境界対策としてフィルタサイズ分だけ反射パディング → ADMM → パディングを切り取って評価。
比較としてメディアンフィルタ(3×3, 5×5)の PSNR / SSIM も出力する。

出力(`--out` のフォルダ):

| ファイル | 内容 |
|---|---|
| `results.json` | 引数、計算時間、各手法の [PSNR, SSIM] |
| `noisy.png` / `restored.png` / `median5.png` | ノイズ画像 / CSC による復元 / メディアン 5×5 |
| `lowfreq.png` / `highfreq.png` | 低周波成分 $x_0$ / 高周波成分(+0.5 して表示) |
| `convergence.png` | 目的関数と主残差の推移 |

#### 結果の例

`camera.png`、ノイズ率 30%、既定のパラメータ(CPU で約 22 秒):

| 手法 | PSNR [dB] | SSIM |
|---|---:|---:|
| ノイズ画像 | 10.04 | 0.090 |
| メディアン 3×3 | 21.48 | 0.657 |
| メディアン 5×5 | 23.25 | 0.708 |
| **L1-L1 CSC (ADMM)** | **26.18** | **0.767** |

## ディレクトリ構成

```
L1L1-CSC-ADMM/
├── src/
│   ├── ops.py      # FFT による畳み込み D・随伴 Dᵀ、ソフトしきい値、勾配の周波数応答
│   ├── admm.py     # solve_x(Sherman–Morrison による x 更新)、admm_l1l1(ADMM 本体)
│   ├── noise.py    # salt & pepper ノイズの付加
│   └── utils.py    # 画像・辞書の読み込み、PSNR / SSIM、画像の保存
├── experiments/
│   ├── check_admm.py    # ランダムな問題での動作確認
│   └── run_baseline.py  # 1 枚の画像でのノイズ除去実験
├── tests/          # pytest のテスト
├── dictionaries/   # 学習済み辞書(G_12x12x36.npy: 12×12 のフィルタ 36 枚)
├── data/           # 入力画像(git 管理外。各自で置く)
├── results/        # 実験結果(git 管理外)
├── conftest.py     # pytest から src を import できるようにするためのファイル
└── requirements.txt
```

### テンソルの形の約束

| 変数 | 形 | 型 |
|---|---|---|
| `filters` | `(K, h, w)` | 実数。辞書フィルタ |
| `Dhat` | `(K, H, W)` | 複素数。フィルタの FFT(`filters_to_fft` で作る) |
| `x` | `(B, K, H, W)` | 実数。係数マップ |
| `s`, `y` | `(B, 1, H, W)` | 実数。画像(値は 0〜1) |

畳み込みは FFT による巡回畳み込み。`filters_to_fft` はフィルタの中心を原点に移してから FFT するので、
再構成画像がずれない。

## 注意

- `data/` と `results/` は `.gitignore` で除外している。`data/camera.png` などの画像はクローン後に各自で用意する。
- `dictionaries/` の辞書は git で管理している。

## 参考文献

- B. Wohlberg, "Efficient Algorithms for Convolutional Sparse Representations," *IEEE Trans. Image Processing*, 2016.
- B. Wohlberg, "Convolutional Sparse Representations as an Image Model for Impulse Noise Restoration," *Proc. IEEE IVMSP Workshop*, 2016.
- SPORCO: https://github.com/bwohlberg/sporco (`ConvL1L1Grd`)

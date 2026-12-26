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
- ${\beta}_m$(`wgr`): マップごとの勾配ペナルティの重み、$G_i$ は縦・横の差分(巡回境界の前進差分)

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

### 収束判定

`admm_l1l1` に `eps_abs`(絶対許容誤差)・`eps_rel`(相対許容誤差)を渡すと、Boyd ら (2011) の 3.3.1 節の方法で収束を判定し、
条件を満たした時点で止める(`n_iter` は最大の反復回数になる)。**どちらも渡さなければ判定せず、`n_iter` 回すべて回す(既定)。**

制約を $[D; I]\,x - [z_0; z_1] = [s; 0]$ と見て、次の両方を満たしたら止める。

- 主残差 $\|r\| = \sqrt{\|Dx - s - z_0\|^2 + \|x - z_1\|^2} \le \varepsilon_\mathrm{pri}$(制約がどれだけ破れているか)
- 双対残差 $\|s_d\| = \rho\,\|D^\top(z_0 - z_0^\mathrm{前回}) + (z_1 - z_1^\mathrm{前回})\| \le \varepsilon_\mathrm{dual}$($z$ がまだ動いているか)

$$
\varepsilon_\mathrm{pri} = \sqrt{p}\,\varepsilon_\mathrm{abs} + \varepsilon_\mathrm{rel} \max(\|[Dx; x]\|, \|[z_0; z_1]\|, \|s\|), \qquad
\varepsilon_\mathrm{dual} = \sqrt{n}\,\varepsilon_\mathrm{abs} + \varepsilon_\mathrm{rel}\,\rho\,\|D^\top u_0 + u_1\|
$$

($p$ は制約の要素数、$n$ は $x$ の要素数)。主残差は毎回調べ、FFT が必要な双対残差は主残差が許容誤差を下回ったときだけ計算する。
バッチ ($B > 1$) のときはバッチ全体で 1 つの残差として判定する。

**$\varepsilon_\mathrm{abs}$ は小さめ(1e-6 程度)にする。** $\sqrt{p}$ が大きい(256×256 の画像 + パディングで約 1700)ため、
よく使われる 1e-4 では絶対の部分(約 0.17)が相対の部分より大きくなり、判定が甘くなる。

`history`(戻り値の 3 つ目)の値はすべてリストで、`log_every` 回ごとと最後の 1 回に記録する。

| キー | 内容 |
|---|---|
| `"iter"` | 何回目の反復か(0 始まり)。実際に回った回数は `history["iter"][-1] + 1` |
| `"obj"` | 目的関数の値 |
| `"r0"`, `"r1"` | 主残差 $\|Dx - s - z_0\|$、$\|x - z_1\|$ |
| `"s"` | 双対残差 $\|s_d\|$ |
| `"u0_max"`, `"u1_max"` | $\|u_0\|_\infty$、$\|u_1\|_\infty$ |
| `"eps_pri"`, `"eps_dual"` | 許容誤差(収束判定を使うときだけ) |

## 環境構築

Python 3.10 + PyTorch 2.14 で動作確認済み。
現在の研究室 PC では NVIDIA ドライバ(CUDA 11.4 相当)が PyTorch の CUDA 13.0 版に対して古く、**GPU は使われず CPU で実行されている**。
GPU を使うには、ドライバを更新するか、ドライバに合う CUDA 版の PyTorch を入れる。
現在は GPU での学習に **Google Colab** を使う(下の「Google Colab で GPU を使う」)。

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

### Google Colab で GPU を使う

「ランタイム → ランタイムのタイプを変更」で GPU を選び、セルで次を実行する。

```bash
!git clone <このリポジトリの URL>
%cd L1L1-CSC-ADMM
!pip install -q pytest
!python -m experiments.download_data         # data/Train400・Set12・BSD68 を取ってくる(数秒)
!python -m pytest -q                       # tests/test_gpu.py も含めて全部 passed になるか確認
!python -m experiments.run_baseline --image data/camera.png --rate 0.3
```

- `data/` の画像は git で管理していない(`.gitignore`)ので、クローンしただけでは `data/camera.png` がない。左の「ファイル」から `data/` にアップロードするか、Google Drive に置いて `--image` でそのパスを指定する。
- Colab には PyTorch・numpy・scipy・scikit-image・matplotlib が最初から入っているので、`pip install -r requirements.txt` はしない(研究室 PC の版に固定されていて、Colab の環境を壊すことがある)。
- Colab のファイルはランタイムが切れると消える。結果は `results/` に保存し、**Colab から GitHub の main に push する**(下の手順)。
- GPU と CPU では計算の順序が少し違うので、結果は完全には一致しない(倍精度で 1e-8 程度、単精度ではもっと大きい差)。ノイズは CPU の乱数で作ってから GPU に移すので、同じ seed なら GPU でも同じノイズになる。

#### 結果を Colab から GitHub に push する

1. GitHub で **Personal Access Token**(パスワードの代わりに使う鍵)を作る。Settings → Developer settings → Fine-grained tokens で、このリポジトリだけに Contents の Read and write 権限を付ける。
2. Colab の左の鍵のアイコン(シークレット)に、名前 `GH_TOKEN` でトークンを登録し、ノートブックからのアクセスを許可する。**トークンをセルに直接書かない**(ノートブックを共有すると漏れる)。
3. 実験が終わったら、次のセルを実行する。

```python
from google.colab import userdata
token = userdata.get("GH_TOKEN")
url = "<このリポジトリの URL>".replace("https://", f"https://x-access-token:{token}@")
!git config user.name "<名前>"
!git config user.email "<GitHub のメールアドレス>"
!git add results
!git commit -m "Colab での実験結果を追加"
!git pull --rebase {url} main       # 研究室 PC 側で push した変更を先に取り込む
!git push {url} HEAD:main
```

- 先に `git pull --rebase` するのは、研究室 PC 側から push した変更と競合しないようにするため。結果ファイルしか足さないので、ふつうは競合しない。
- GitHub は 1 ファイル 100 MB までしか受け付けない。学習済みモデル(`.pt`)は数十 KB なので問題ないが、大きなファイルを `results/` に置かない。
- 研究室 PC で結果を見るときは `git pull` する。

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
- `tests/test_admm_l1l1.py` : 目的関数の減少、主残差の収束、双対変数の上界 $\|u_0\|_\infty \le 1/\rho$・$\|u_1\|_\infty \le \lambda/\rho$、インパルスフィルタ + 勾配ペナルティ版の収束
- `tests/test_admm_l2.py` : 比較手法の `admm_l2`(L2 データ項)。FISTA で解いた答えと目的関数の値が一致、ノイズ用マップがインパルスノイズを吸い取る
- `tests/test_convergence.py` : 収束判定。許容誤差なしなら全反復を回す、判定しても $x$ が変わらない、止まった時点で両方の残差が許容誤差以下、許容誤差を厳しくすると反復が増え目的関数が収束値に近づく、双対残差が定義どおり
- `tests/test_noise.py` : ノイズ率と値、同じ seed で同じノイズ、入力を書き換えない
- `tests/test_unfolded.py` : 深層展開ネットワーク。学習前は T 回で止めた `admm_l1l1` と一致、層ごとの ρ、勾配、パディング、フィルタの射影。比較手法 `UnfoldedL2` も、学習前は T 回で止めた `admm_l2` と一致、層ごとの ρ・α、勾配(最後の層の λ・α は構造上 0)、float32・12×12 のフィルタ。T < 1 はエラー。ρ の下限 `rho_min`(下限を下回らない、学習前は admm_l2 と一致、不正な値はエラー)
- `tests/test_data.py` : パッチの切り出し(枚数と中身)、データ拡張の 8 通り、学習用・検証用の分割、`psnr_mean`
- `tests/test_train.py` : 学習スクリプトが小さな人工データで数ステップ回って保存できる、学習前の検証 PSNR が従来 ADMM(T 回)と同じ、再開しても続けて学習したのと同じ結果になる、再開時に条件を変えるとエラー。`--data_term l2` の学習と再開、l2 で初期値を省略するとエラー、古い L1 のチェックポイントを l2 で再開するとエラー、`--rho_min` の記録・読み込みと再開時の確認
- `tests/test_tune.py` : λ・μ の探索が学習スクリプトと同じ検証画像・同じノイズを使っている(反復回数 = T で学習前の検証 PSNR と一致。`--data_term l2` でも)
- `tests/test_evaluate.py` : 最終評価で、学習前のモデル(T 層)と T 回で止めた従来 ADMM が同じ値になる(同じノイズ・同じ前処理)。保存する代表画像。L2 版のチェックポイントを `UnfoldedL2` として読み込む
- `tests/test_figures.py` : 発表用の図と表(`make_figures.py`)が、小さな偽の評価結果からすべて作られる
- `tests/test_gpu.py` : GPU で CPU と同じ結果になるか(ノイズ、`admm_l1l1`・`admm_l2`、深層展開(L1・L2)の出力と勾配)、GPU と CPU をまたいだ学習の再開。GPU がないとスキップ

現在 87 個(test_ops 7、test_admm 6、test_admm_l1l1 6、test_admm_l2 4、test_convergence 5、test_noise 6、test_unfolded 23、test_data 8、test_train 9、test_tune 2、test_evaluate 3、test_figures 1、test_gpu 7)。全部で 50 秒ほどかかる。GPU がない PC では `80 passed, 7 skipped` が正常。

### 動作確認(ランダムな問題で ADMM を回す)

```bash
python -m experiments.check_admm
```

### インパルスノイズ除去の実験

```bash
python -m experiments.run_baseline --image data/camera.png --rate 0.3 --lam 2.5 --mu 10

# 収束するまで回す(最大 2000 回)
python -m experiments.run_baseline --image data/camera.png --n_iter 2000 --eps_abs 1e-6 --eps_rel 1e-3
```

| 引数 | 既定値 | 意味 |
|---|---|---|
| `--image` | (必須) | 入力画像(カラーならグレースケールに変換) |
| `--dict` | `dictionaries/G_12x12x36_proj.npy` | 辞書 `(K, h, w)` の `.npy`(射影済み。学習・評価と同じ) |
| `--rate` | 0.3 | ノイズを入れる画素の割合 |
| `--lam` | 2.5 | L1 正則化パラメータ $\lambda$ |
| `--mu` | 10.0 | 低周波マップの勾配ペナルティ $\mu$ |
| `--rho` | 10.0 | ADMM のペナルティ $\rho$ |
| `--n_iter` | 200 | 反復回数(収束判定を使うときは最大の反復回数) |
| `--eps_abs` | なし | 収束判定の絶対許容誤差(省略時は判定しない。使うなら 1e-6 程度) |
| `--eps_rel` | なし | 収束判定の相対許容誤差(省略時は判定しない。1e-3 や 1e-4) |
| `--seed` | 0 | ノイズの乱数の種 |
| `--device` | 自動 | `cuda` / `cpu`(省略時は GPU があれば `cuda`) |
| `--out` | `results/baseline` | 結果の保存先 |

処理の流れ: ノイズ付加 → 辞書の先頭にインパルスフィルタを追加 → 境界対策としてフィルタサイズ分だけ反射パディング → ADMM → パディングを切り取って評価。
比較としてメディアンフィルタ(3×3, 5×5)の PSNR / SSIM も出力する。

出力(`--out` のフォルダ):

| ファイル | 内容 |
|---|---|
| `results.json` | 引数、計算時間、実際の反復回数 `n_iter_run`、収束したか `converged`(判定しないときは `null`)、各手法の [PSNR, SSIM] |
| `noisy.png` / `restored.png` / `median5.png` | ノイズ画像 / CSC による復元 / メディアン 5×5 |
| `lowfreq.png` / `highfreq.png` | 低周波成分 $x_0$ / 高周波成分(+0.5 して表示) |
| `convergence.png` | 目的関数、主残差 r0・r1、双対残差 s の推移(横軸は反復回数。判定を使ったときは許容誤差も点線で描く) |

#### 結果の例

`camera.png`、ノイズ率 30%、既定のパラメータ(CPU で約 22 秒):

| 手法 | PSNR [dB] | SSIM |
|---|---:|---:|
| ノイズ画像 | 10.04 | 0.090 |
| メディアン 3×3 | 21.48 | 0.657 |
| メディアン 5×5 | 23.25 | 0.708 |
| **L1-L1 CSC (ADMM)** | **26.18** | **0.767** |

既定の 200 回では収束していない(最後まで残るのは双対残差)。同じ条件で収束判定を使うと次のとおり:

| 設定 | 反復回数 | PSNR [dB] | SSIM |
|---|---:|---:|---:|
| 判定なし(既定) | 200 | 26.18 | 0.767 |
| `--eps_abs 1e-6 --eps_rel 1e-3` | 496 で収束 | 26.21 | 0.768 |
| `--eps_abs 1e-6 --eps_rel 1e-4` | 775 で収束 | 26.21 | 0.768 |

### 深層展開ネットワークの学習

```bash
python -m experiments.download_data                                     # 最初に 1 回
python -m experiments.train_unfolded --rate 0.3 --out results/unfolded_T10_r30          # (a) 30% 専用
python -m experiments.train_unfolded --rate_range 0.1 0.5 --out results/unfolded_T10_r10-50  # (b) 10〜50%
```

Train400 から `--n_val` 枚(既定 10 枚)を検証用に分け、残り 390 枚から 64×64 のパッチをストライド 10 で全部切り出す(56,160 枚。バッチ 8 で 1 エポック 7,020 ステップ)。
バッチごとに反転・回転のデータ拡張とノイズ付加(毎回新しいノイズ)をし、MSE を Adam で小さくしてからフィルタを射影する。
学習前と各エポックの終わりに、検証用画像の全体で PSNR を計算する(ノイズの seed は固定)。
学習前の値は「T 回で止めた従来 ADMM」と同じ。主な引数(すべては `--help`):

| 引数 | 既定値 | 意味 |
|---|---|---|
| `--rate` / `--rate_range MIN MAX` | 0.3 / なし | 学習のノイズ率。`--rate_range` を指定すると 1 枚ごとに一様乱数 |
| `--T` | 10 | 層数 |
| `--shared` | なし | λ・μ・ρ を全層で共有(省略時は層ごと) |
| `--lam`, `--mu`, `--rho` | 2.5, 10, 10 | 初期値 |
| `--dict` | `dictionaries/G_12x12x36_proj.npy` | 辞書の初期値 |
| `--epochs` | 5 | エポック数(GPU で T=10 なら 1 エポック約 17 分) |
| `--resume` | なし | `--out` の `last.pt` から再開する(同じ引数で実行。`--epochs`・`--device`・`--out` は変えてよい。GPU で保存したものを CPU で再開してもよい) |
| `--max_steps` | なし | この回数で打ち切る(動作確認用) |
| `--batch`, `--patch`, `--stride` | 8, 64, 10 | バッチ、パッチの大きさ、切り出しの間隔 |
| `--lr_scalar`, `--lr_filter` | 1e-2, 1e-4 | λ・μ・ρ(l2 では α も)とフィルタの学習率 |
| `--data_term`, `--alpha` | l1, なし | `l2` にすると比較手法(L2 データ項 + ノイズ用インパルスフィルタ、`UnfoldedL2`)を学習する。`--alpha` はノイズ用マップの重み α の初期値。**l2 では `--lam`・`--mu`・`--rho`・`--alpha` を必ず指定する**(L1 用の既定値だと λ・α の勾配が 0 になるため。`tune_admm.py --data_term l2` で決めた値を渡す) |
| `--rho_min` | 0 | ρ の下限(ρ = rho_min + Softplus なので、学習しても rho_min より小さくならない)。0 なら下限なし。L2 版では ρ が小さくなりすぎて学習パッチより大きな画像で崩れたので付ける(2026-12-25) |
| `--no_aug` | なし | データ拡張をしない |
| `--n_val`, `--val_rates`, `--val_seed` | 10, 自動, 0 | 検証の枚数・ノイズ率・ノイズの種 |
| `--device` | 自動 | `cuda` / `cpu` |

保存されるもの(エポックごと):`last.pt`・`best.pt`(最後 / 検証 PSNR が最良のモデル。`last.pt` には再開用に Adam と乱数の状態も入る)、`history.json`(損失、検証 PSNR、層ごとの λ・μ・ρ)、`curves.png`。

### 従来 ADMM の λ・μ を検証用画像で選ぶ

```bash
python -m experiments.tune_admm --rate 0.3 --lam 2.0 2.25 2.5 --mu 10 15 20 --out results/tune_admm_r30
```

深層展開の検証と同じ画像・同じノイズで、λ と μ の全組み合わせの PSNR(200 反復、1 枚ずつの平均)を計算し、`results.json` に保存する。1 組み合わせ CPU で約 2 分。

`--data_term l2` にすると、比較手法(L2 データ項 + ノイズ用インパルスフィルタ)の λ・α・μ を探す(ρ の既定は 1)。L2 版の深層展開の初期値を決めるためのもの:

```bash
python -m experiments.tune_admm --data_term l2 --rate 0.3 --out results/tune_admm_l2_r30
```

### 最終評価(テスト画像)

```bash
python -m experiments.evaluate --models results/unfolded_T10_r30/best.pt --out results/eval
```

Set12・BSD68 で、ノイズ率 10・30・50・70% のノイズ画像(画像 i に seed = i で固定)を、従来 ADMM(λ=2.5、μ=10、ρ=10、収束まで)と `--models` の学習済みモデル(複数可。名前はフォルダ名)で復元し、PSNR・SSIM・1 枚あたりの時間を計算する。保存するもの:`results.json`(1 枚ずつの値と平均)、`summary.md`(平均の表)、`images/`(代表画像 cameraman の全手法・全ノイズ率の復元画像)。収束までの従来 ADMM が重いので、Colab の GPU で回す。

### 発表用の図と表

```bash
python -m experiments.make_figures --eval results/eval_l2 --out results/figures
```

`evaluate.py` の結果から、ノイズ率と PSNR の折れ線(30% で学習・10〜50% で学習のモデルごと)、L1 版の層数の比較、代表画像の復元画像と拡大図(`--img_rates` のノイズ率ごと、拡大範囲は `--crop`)、平均 PSNR・SSIM の表(画像と Markdown)を作る。CPU で数秒。

## ディレクトリ構成

```
L1L1-CSC-ADMM/
├── src/
│   ├── ops.py      # FFT による畳み込み D・随伴 Dᵀ、ソフトしきい値、勾配の周波数応答
│   ├── admm.py     # solve_x(Sherman–Morrison による x 更新)、admm_l1l1(ADMM 本体)、admm_l2(比較手法)
│   ├── noise.py    # salt & pepper ノイズの付加
│   ├── unfolded.py # 深層展開ネットワーク UnfoldedL1L1、比較手法 UnfoldedL2、フィルタの射影
│   ├── data.py     # 学習データ(検証用の分割、パッチの切り出し、データ拡張)
│   └── utils.py    # 画像・辞書の読み込み、PSNR / SSIM、画像の保存
├── experiments/
│   ├── check_admm.py    # ランダムな問題での動作確認
│   ├── run_baseline.py  # 1 枚の画像でのノイズ除去実験
│   ├── download_data.py # Train400・Set12・BSD68 を DnCNN の GitHub から取得
│   ├── train_unfolded.py # 深層展開ネットワークの学習
│   ├── tune_admm.py     # 従来 ADMM の λ・μ(l2 では λ・α・μ)を検証用画像で探索
│   ├── evaluate.py      # テスト画像(Set12・BSD68)での最終評価
│   └── make_figures.py  # 発表用の図と表(evaluate.py の結果から)
├── tests/          # pytest のテスト
├── dictionaries/   # 学習済み辞書(G_12x12x36.npy: 12×12 のフィルタ 36 枚)
├── data/           # 入力画像(git 管理外。各自で置く)
├── results/        # 実験結果(Colab から push するので git で管理)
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
- S. Boyd, N. Parikh, E. Chu, B. Peleato, and J. Eckstein, "Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers," *Foundations and Trends in Machine Learning*, vol. 3, no. 1, pp. 1–122, 2010.(収束判定:3.3.1 節)

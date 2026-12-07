# esp32-ir-finger-tracker

<p align="center">
  <a href="README.md">English</a> | <a href="README_CN.md">简体中文</a> | <b>日本語</b>
</p>

低コストな **ESP32-CAM / ESP32-S3-CAM** モノクロ／赤外線（IR）単眼カメラを用いて、**Meta Quest 3** などの VR コントローラーに **Valve Index 風の4本指独立トラッキング**（人差し指・中指・薬指・小指）を実装する DIY プロジェクトです。

> **60秒でクローン＆即実行** —— 最新の主力モデル **V6-MNV4-Medium**（`ONNX FP16 17.4 MB`・`Apple CoreML FP16 17.3 MB`）、CPU両手高速版 **V6-MNV3-Large**（`ONNX FP16 9.3 MB`）と5秒間の赤外線サンプル動画を同梱済み。リアルタイム推論に **PyTorch は不要** です。

![両手同時ライブトラッキングプレビュー](assets/dual_live_preview.jpg)

---

## 主な特徴

- **未知データ（公式ホールドアウト `E1` & `E2`、4,956フレーム）で高精度**：
  - 平均屈曲誤差（MAE）**`4.21° – 4.64°`**（相関係数 **`r = 0.959 – 0.960`**、薬指 `r = 0.9657`、小指 `r = 0.9628`）
  - 指の重なり・オクルージョン時 **`4.68° – 4.84°`**、スプレイ角 **`7.31° – 8.81°`**
  - **4次元カール値（`curl01` / `curl_deg`）**、**12次元独立関節角（`MCP / PIP / DIP`）**、**3次元指間スプレイ角（`splay_deg`）** をリアルタイム出力
- **単一モデルで右手・左手・両手同時トラッキングに対応**：
  - **8.89M パラメータ**の共有モデル1つで右手・左手・両手同時推論を実行。左手は入力画像を自動反転し、解剖学的に正しい左手 3D スケルトンを描画（左右ミラー一致誤差 **`0.000000°`**）。左右独立の GRU 状態・フィルタを保持します。
- **ゼロ遅延・P0 安定化 ＆ 自動バックエンドルーティング（`--backend auto`）**：
  - **クロスプラットフォーム最適選択**：Apple Silicon では **CoreML FP16 `V6-MNV4`**（`0.73–0.92 ms`・**1,080–1,370 FPS**）、GPU 環境では **CUDA/DirectML FP16 `V6-MNV4`**、純 CPU の両手モードでは **`V6-MNV3 ONNX FP16`**（`4.97 ms/手`・両手 **94–100 FPS**）を自動選択し、CPU FP16 のテール遅延を回避。
  - **屈曲連動スプレイゲーティング ＆ 校正済み信頼度**：握り込み時のジンバルロック揺れを **37–43% 低減**（開手スプレイ影響 `<0.03°`）。温度スケーリング済み `sigma_deg`（`ECE 1.68° → 0.38°`）と `confidence` を UDP JSON でリアルタイム配信。
- **V6 クロスパーソン物理ドメインランダム化**：
  - 3D透視傾き・異方性指幅スケール・合成IR背景・モーションブラー・IRグレア・ESP32低ビットレート劣化・Model EMA で学習。
- **外部アプリ連携 & ファームウェア同梱**：
  - **UDP JSON ストリーミング**（`--udp 127.0.0.1:9000`）で Unity / Unreal / VRChat OSC / SteamVR ドライバへ即連携可能。
  - 露出固定・フリッカー防止済みの **ESP32-S3 / ESP32-CAM** 用ファームウェアを同梱（`firmware/esp32_quest3_handcam/`）。

---

## クイックスタート（PyTorch 不要）

### 1. 最小ランタイム依存のインストール
```bash
pip install -r requirements.txt
```
*（Apple Silicon Mac で 1,700+ FPS の CoreML バックエンドを使う場合は追加で `pip install coremltools`）*

### 2. 同梱の5秒デモ動画で動作確認
```bash
# 右手のみ
python run_live.py --demo --hand right --loop

# 左手のみ（自動反転 + 左手 3D スケルトン）
python run_live.py --demo --hand left --loop

# 両手同時トラッキング（左 + 右）
python run_live.py --demo --dual --loop

# macOS Apple Silicon 超高速 CoreML モード（上記オプションと併用可能）
python run_live.py --demo --dual --loop --backend coreml
```

### 3. 実機 ESP32 カメラ接続 + UDP JSON 配信
```bash
# 左手 ESP32 単体
python run_live.py --hand left --source http://192.168.1.101:81/stream

# 両手 ESP32 同時トラッキング + UDP JSON 配信
python run_live.py --dual \
  --left_source  http://192.168.1.101:81/stream \
  --right_source http://192.168.1.102:81/stream \
  --udp 127.0.0.1:9000
```

別ターミナルで UDP JSON 受信を確認：
```bash
python scripts/udp_receiver_demo.py --port 9000
```

### ライブ画面ショートカットキー（再起動なしで向き調整可能）
| キー | 動作 |
| :---: | :--- |
| `l` | **左手**のミラー反転モード切替（`NONE / H-FLIP / V-FLIP / 180`） |
| `r` | **右手**のミラー反転モード切替（`NONE / H-FLIP / V-FLIP / 180`） |
| `f` | 片手モード時のミラー反転切替 |
| `t` | カメラ映像を `90°` ずつ回転（基板の取り付け向きに対応） |
| `s` | `VelocityAdaptiveSpring` スムージングの ON / OFF |
| `g` | 高屈曲スプレイ角ジンバルロック抑制ゲーティングの ON / OFF |
| `Space` | GRU の時系列メモリをリセット |
| `q` / `ESC` | 終了 |

> **取り付け調整のコツ**：`l` / `r` / `t` キーを使い、IR プレビュー上で**グリップが左下、指先が右向き（下から人差し指→小指）**になるように合わせてください。

---

## モデルアーキテクチャ（`Quest3HandV5Net`）

```mermaid
flowchart LR
    A["IR画像 (192x256)<br/>+ CoordConv (X, Y)"] --> B["MobileNetV4-Medium / MNV3-Large<br/>マルチスケール FPN (24x32)"]
    B --> C["4本指空間アテンション<br/>(人差し指/中指/薬指/小指)"]
    C --> D["4-Token Transformer<br/>指間オクルージョン推論"]
    D --> E["単一フレーム直結ヘッド<br/>(ゼロ遅延ベース姿勢)"]
    D --> F["2層 dt-GRU<br/>(実フレーム間隔 dt 入力)"]
    E --> G["ゲート付き残差融合<br/>mu = vis + gate * delta_gru<br/>+ 不確実性 sigma"]
    F --> G
    G --> H["速度適応スプリングフィルタ<br/>& ジンバルロック回避 3D FK"]
```

- **Global Average Pooling を使わない理由**：4本指それぞれの専用空間アテンションマップを学習することで、手前の指が奥の薬指・小指の特徴を打ち消す問題を防ぎます。
- **単一フレーム直結残差 + ゲート付き `dt-GRU`**：純粋な RNN/GRU は急な指の動きで1〜2フレームの遅延を生みます。視覚直結ヘッドに学習ゲート付き GRU 補正を加えることで、**高速動作時のゼロ遅延**と**一時的な遮蔽・Wi-Fi ドロップへの耐性**を両立しています。
- **4本指に特化した設計（親指を除外）**：Quest 3 コントローラー下部の IR 視点では親指がグリップとフェイスプレートに大きく遮蔽されます。4本指専用トランクに集中することで負の転移を防ぎ、実用精度を最大化しました。

---

## ベンチマーク（公式ホールドアウト `E1` & `E2`）

2視点（iPhone + Mac）の **WiLoR** 3D 教師データとハードウェアタイムスタンプを統合した **25テイク（66,492フレーム）** で学習し、学習に一切使っていない **2テイク（`E1`・`E2`、計 4,956フレーム）** で厳密評価した結果です。

| モデル | パラメータ数 | `E1` Curl MAE | `E1` 平均 `r` | `E1` 遮蔽 | `E2` Curl MAE | `E2` 平均 `r` | `E2` 遮蔽 | CoreML (M4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V6-MNV4-Medium`（標準）** | **8.89M** | **4.64°** | **0.9591** | **4.84°** | **4.21°** | **0.9599** | **4.68°** | **0.92 ms (1081 FPS)** |
| `V6-MNV3-Large`（超軽量） | 4.65M | 4.72° | 0.9571 | 4.81° | 4.82° | 0.9513 | 4.72° | 0.64 ms (1558 FPS) |
| `V5-MNV3-Large`（前世代） | 4.65M | 4.96° | 0.9551 | 5.01° | 4.61° | 0.9529 | 5.40° | 0.56 ms (1780 FPS) |
| `V5-ConvNeXt-Atto` | 4.97M | 5.75° | 0.9370 | 6.13° | 6.04° | 0.9200 | 6.76° | — |

![ホールドアウトベンチマーク比較](assets/showdown_benchmark.png)

### 学習された4本指空間アテンション ＆ ホールドアウト検証
| 4本指空間アテンションマップ（`E1`） | 4本指ホールドアウト実写検証（`E1/E2`） |
| :---: | :---: |
| ![4本指空間アテンション](assets/attention_maps.jpg) | ![4本指ホールドアウト検証](assets/clean4_verify_strip.jpg) |

---

## 学習 ＆ モデルエクスポート

> **プライバシーについて**：本リポジトリには生の撮影動画や学習用データセットは一切含まれていません。学習コード、ファームウェア、推論ランタイム、学習済みデプロイモデルのみを公開しています。

学習用の全依存関係をインストール：
```bash
pip install -r requirements-train.txt
```

**V6 学習パイプライン**（物理ドメインランダム化・双方向教師蒸留対応、Colab A100/H100 ノートブックは `training/` を参照）：
```bash
python training/v6_distill_pipeline.py \
  --data_dir data/dataset_v5 \
  --out_dir checkpoints_v6 \
  --stage students \
  --student_epochs 18
```

軽量ローカル学習スクリプト（`scripts/train.py`）：
```bash
python scripts/train.py \
  --data_dir data/dataset_v5 \
  --out_dir checkpoints_v5 \
  --backbone mobilenetv3_large_100 \
  --epochs 18
```

**ONNX FP32/FP16** および **Apple CoreML FP16** へのエクスポート：
```bash
python scripts/export_models.py \
  --ckpt checkpoints_v6/student_mnv4_medium.pt \
  --out_dir models \
  --tag v6_mnv4_medium
```
*（Linux / Windows 環境では `--skip_coreml` を付けてください。）*

---

## ESP32 カメラファームウェア

ソースコード：[firmware/esp32_quest3_handcam/esp32_quest3_handcam.ino](firmware/esp32_quest3_handcam/esp32_quest3_handcam.ino)
- **Seeed XIAO ESP32-S3 Sense** および **AI Thinker ESP32-CAM** に対応
- 自動露出（`AEC=0`）・自動ゲイン（`AGC=0`）を無効化しグレースケール出力に固定することで、指の開閉による明るさ変動（露出ポンピング）を防止
- **HTTP MJPEG**（`http://<ESP32_IP>:81/stream`）と低遅延 **UDP 分割 JPEG** の両対応、さらに HTTP 経由の露出・LED リアルタイム調整（`/control?aec=260&gain=6&led=64`）を実装

---

## リポジトリ構成

```text
esp32-ir-finger-tracker/
├── run_live.py                         # PyTorch不要のライブ推論ツール（右手 / 左手 / 両手 + 自動ルーティング + UDP）
├── quest3_hand/
│   ├── model.py                        # Quest3HandV5Net + ONNX / CoreML エクスポートラッパー
│   ├── filtering.py                    # P0 スプレイゲーティング・sigma 校正・VelocityAdaptiveSpring
│   ├── kinematics.py                   # 符号付き矢状面屈曲角・ジンバルロック回避 3D FK・描画
│   └── augment.py                      # IR 前景セグメンテーション & GPU ドメインランダム化
├── training/
│   ├── v6_distill_pipeline.py          # V6 学習・物理ドメインランダム化・教師蒸留パイプライン
│   ├── Quest3_Hand_V6_Colab_A100.ipynb # Google Colab A100 用ノートブック
│   └── V6_H100_Resume.ipynb            # Colab H100 レジューム学習ノートブック
├── scripts/
│   ├── train.py                        # 軽量ローカル学習スクリプト
│   ├── export_models.py                # ONNX FP32/FP16 & Apple CoreML FP16 変換ツール
│   ├── verify_p0_runtime.py            # P0 ランタイム自動回帰テスト
│   └── udp_receiver_demo.py            # 最小 UDP JSON 受信サンプル
├── firmware/
│   └── esp32_quest3_handcam/           # 露出固定・高FPS ESP32-S3 / ESP32-CAM ファームウェア
├── models/
│   ├── quest3_hand_v6_mnv4_medium_fp16.onnx   # V6 主力 FP16 ONNX 重み（17.4 MB）
│   ├── quest3_hand_v6_mnv4_medium.mlpackage/  # V6 主力 Apple CoreML FP16 重み（17.3 MB）
│   ├── quest3_hand_v6_mnv3_large_fp16.onnx    # V6 CPU両手高速 FP16 ONNX 重み（9.3 MB）
│   └── quest3_hand_v6_mnv3_large.mlpackage/   # V6 超軽量 Apple CoreML FP16 重み（9.2 MB）
└── assets/                             # プレビュー画像 & 5秒サンプル IR 動画
```

## 謝辞

本プロジェクトの初期バージョンのアイデアを考案し、学習および評価に使用したすべてのマルチビュー＆ESP32テストデータを提供してくださった **[@jerryhu07](https://github.com/jerryhu07)** 氏に心より感謝いたします。

## ライセンス

MIT License —— 詳細は [LICENSE](LICENSE) を参照してください。

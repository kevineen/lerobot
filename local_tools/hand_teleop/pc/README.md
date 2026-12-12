# pc/ — PC / thor で MediaPipe を動かして Pi に送る

`producer_py.py` はカメラや動画ファイルを読み、MediaPipe で手の関節点を求め、Pi の `run_server.py` に送ります。
`hand_teleop` ディレクトリ全体を PC にコピーしてください（`../wire.py` を読みます）。

## セットアップ

Python 3.10〜3.12 を想定します。

**Ubuntu / thor**

```bash
cd hand_teleop/pc
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # ヘッドレスなら opencv-python を opencv-python-headless に
```

**Windows（Main PC）**

```powershell
cd hand_teleop\pc
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

WSL からは USB カメラを直接読めないことが多いので、Windows 側の Python で実行してください。

## 実行

```bash
# カメラ（番号が分からなければ --list-cameras）
python producer_py.py --pi ws://<pi-ip>:8790/ws --source 0

# 録画した動画（BV100 やスマホ）。0.5 倍速で確かめる
python producer_py.py --pi ws://<pi-ip>:8790/ws --source clip.mp4 --speed 0.5

# 関節点を保存して、後で Pi から再生
python producer_py.py --pi ws://<pi-ip>:8790/ws --source clip.mp4 --dump landmarks.jsonl
# Pi 側: python ../tools/replay_landmarks.py landmarks.jsonl ws://127.0.0.1:8790/ws
```

キー: `Space` 長押し = ENGAGE / `T` = 切替 / `Esc`・`S` = 停止（ESTOP）/ `Q` = 終了。
（`pynput` が無い環境では、動画ウィンドウをクリックしてから `Space` で切替）

`--engage always` はキーなしで追従し続けます。再生・試験専用です。

## 注意

- MediaPipe のモデルファイル（約 8MB）は初回に `~/.cache/hand_teleop/` へダウンロードします。
- `--delegate gpu` は Linux のみ。既定は CPU です（デスクトップ CPU なら 30fps を狙えます）。
- Web カメラは既定で左右反転します。録画動画は反転しません。
- このスクリプトの MediaPipe 部分は、Pi では動作確認できていません（Pi に `libEGL` / `libGL` が無いため）。PC での初回実行時に確認してください。

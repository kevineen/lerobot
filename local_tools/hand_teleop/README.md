# hand_teleop — 手の動きで SO-102 + AmazingHand を動かす

カメラに映した手を MediaPipe で追跡し、**指 4 本 → AmazingHand**、**手のひらの動き → SO-102 の腕 5 軸**に反映します。
Seeed Wiki の「MediaPipe Hand Tracking Demo」（指だけ）に、腕の操作と安全策を足したものです。
送信側は Quest 3 のブラウザ（WebXR ハンドトラッキング）にもできます（§3-D）。どちらも Pi 側の変換先は同じ 21 点で、安全策は共通です。

```text
入力                    認識・変換の場所                     Pi 4（ポート 8790）                実機
PC の Web カメラ   ─┐
スマホ カメラ       ├─ ブラウザ（web/index.html）  ─┐
PC/thor のカメラ    ├─ Python（pc/producer_py.py） ─┼→ WebSocket → run_server.py ─→ SO-102 腕（5 軸）
BV100・スマホの録画 ─┘                                   ランドマーク    マッピング + 安全策 ─→ AmazingHand（指 4 本）
Quest 3 のブラウザ ─── WebXR（web/xr.html、HTTPS）──┘  （25 関節は xr.py が 21 点へ変換）
```

- **Pi には MediaPipe は不要**です。Pi は手の関節点（21 点）を受け取ってロボットを動かすだけです。
- **Quest 3 はカメラも推論も不要**です。ヘッドセットが関節を測り、ページはそれを送るだけです。
- 映像ソース・推論場所・モデルは差し替えられます。Pi 側は「関節点を WebSocket で送る」ものなら何でも受け付けます（形式: `wire.py`）。Quest の WebXR 関節は `xr.py` が 21 点へ変えます。

| 知りたいこと | 文書 |
|---|---|
| 動かし方・調整のしかた | 本文 |
| 仕組み（状態遷移、メッセージ形式、マッピングの式、安全策の全体） | [docs/design.md](docs/design.md) |
| どこまで確認していて、何が未確認か。再現コマンド | [docs/verification.md](docs/verification.md) |
| BV100 は使えるか、SuperDex は使えるか、Quest 3 への置き換え | [docs/research.md](docs/research.md) §1〜§5 |
| 入力方式の比較と商用利用（カメラ / Quest 3 / RTMPose / SuperDex） | [docs/research.md](docs/research.md) §9 |
| ラボの手順書・独占ルール（他の操作ツールとの併用禁止など） | `~/robot/so101-lab/docs/26_hand_tracking_teleop.md` |

## 場所

`~/robot/lerobot-soarm-amazinghand/local_tools/hand_teleop/`。フォークの `src/` は変更していません。

| ファイル | 役割 |
|---|---|
| `run_server.py` | 本体。Pi で起動。WebSocket 受信 + 30Hz の制御ループ + CSV ログ |
| `mapping.py` | 関節点 → 指カール・手のひら特徴 → 関節目標（純関数） |
| `teleop.py` | 状態機械（待機 / 追従 / 保持 / 無効） |
| `robot_io.py` | ロボット接続。`none` = ドライラン、`so102_amazing_hand` = 実機 |
| `landmark_server.py` | aiohttp の Web / WebSocket サーバ |
| `wire.py` | メッセージ形式（すべての送信側がこれに合わせる） |
| `xr.py` | Quest の WebXR 関節（25 個）を 21 点へ変え、デッドマンスイッチ（もう一方の手のグー）を判定する（純関数） |
| `synth.py` | テスト用の合成ランドマーク |
| `web/index.html` + `web/app.js` | ブラウザ側（MediaPipe はブラウザで動く） |
| `web/xr.html` + `web/xr.js` | Quest 3 のブラウザで開くページ。WebXR の関節と頭の位置を送るだけ（第三者スクリプトなし） |
| `pc/producer_py.py` | PC / thor 用の Python 送信側（使い方は `pc/README.md`） |
| `config/default.yaml` | ゲイン・符号・角度範囲。書き換えて再起動すれば反映 |
| `config/quest.yaml` | Quest 用の設定（`curl_source: world` と `quest:` の既定値）。腕は既定と同じ |
| `tools/fake_producer.py` | カメラなしで試すための合成データ |
| `tools/fake_xr_producer.py` | Quest なしで試すための合成 WebXR 関節 |
| `tools/make_tls_cert.py` | Quest がページを開くのに必要な自己署名証明書を `~/.config/hand_teleop/tls/` に作る |
| `tools/replay_landmarks.py` | 記録した関節点列を Pi から再送 |
| `tests/` | `unittest`（111 テスト） |

## 1. まずドライランで試す（ロボットなし・何も接続しない）

```bash
cd ~/robot/lerobot-soarm-amazinghand
.venv/bin/python local_tools/hand_teleop/run_server.py --robot none --control arm_hand
# 別のターミナル
.venv/bin/python local_tools/hand_teleop/tools/fake_producer.py ws://127.0.0.1:8790/ws
```

状態が `idle → engaged` になり、関節目標が動けばOKです。`--pause-at 5` を付けると「途切れ」の確認ができます。
ブラウザで映像を出す前に、この状態で `http://<Pi の IP>:8790/` を開くとページと送信の流れを確認できます。

## 2. 実機で動かす（トルク ON・立ち会い）

**前提**: Web Remote（:8765）/ LeLab（:8000）/ Quest ブリッジ（:8870）を先に止める（`so101-lab/docs/07` の独占ルール）。

2026-12-12 時点の接続（PING のみで確認）:

| デバイス | by-id パス |
|---|---|
| 腕（SO-102、5 サーボ） | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00` |
| ハンド（STS3032 ×8） | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00` |

```bash
cd ~/robot/lerobot-soarm-amazinghand
# ① まず指だけ
.venv/bin/python local_tools/hand_teleop/run_server.py \
  --robot so102_amazing_hand --control hand \
  --arm-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00 \
  --hand-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00

# ② 慣れたら腕も（1 ティックあたりの関節移動を 2 に制限）
.venv/bin/python local_tools/hand_teleop/run_server.py \
  --robot so102_amazing_hand --control arm_hand --max-relative-target 2 \
  --arm-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00 \
  --hand-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00

# ③ 手首のサーボ（4・5 番）を STS3250 に換えたあと。型番の指定と、再キャリブレーション用の別 ID
.venv/bin/python local_tools/hand_teleop/run_server.py \
  --robot so102_amazing_hand --control arm_hand --max-relative-target 2 \
  --wrist-layout wrist_sts3250 --robot-id amazing_hand_follower_wrist3250 \
  --arm-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00 \
  --hand-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00
```

`--wrist-layout`（既定 `stock`）はバス上のサーボの型番の宣言です。換装後も `stock` のままだと接続時に型番が合わず止まります。`--robot-id` はキャリブレーションファイルの名前で、換装した腕は `calibrate_arm.py --id <同じ ID>` で別に作ります。手順は so101-lab の `docs/27_wrist_load_measure.md`。

起動すると:

1. lerobot の読み込みと接続に **Pi 4 で 30 秒ほど**かかります。この途中でシリアルポートを開きます（まだトルク OFF）。
2. 接続時に**トルクが ON になり、ハンドが開きます**。腕は今の姿勢を保持します。
3. Pi のコンソールで **Enter** を押すまで動きません（`disarmed`）。
4. ブラウザなどの **ENGAGE を長押ししている間だけ**追従します。離すとその場で保持します。

Pi のコンソール: `Enter` = 動作を有効化 / `x` = 保持 / `q` = 終了 / `Ctrl+C` = 停止（トルク OFF・**腕が脱力するので支える**）。

**実機の動作はまだ確認していません**（指の向き・範囲、腕の符号・ゲイン）。初回はラボのチェックリスト（`so101-lab/docs/checklists/hand_tracking_teleop.checklist.md`）の順に進めてください。

## 3. 映像を Pi に送る

### A. ブラウザ（PC の Web カメラ）— 手軽

カメラを使うにはページを **HTTPS か localhost** で開く必要があります。PC から SSH 転送するのが確実です。

```bash
# PC（Windows の PowerShell でも可）
ssh -N -L 8790:127.0.0.1:8790 <user>@<pi-ip>
# ブラウザで http://localhost:8790/ を開く →「カメラで開始」
```

- `Space` 長押し = 追従 / `T` = 切替 / `Esc`・`S`・「停止」= ESTOP（Pi のコンソールで Enter するまで再開しない）
- 「動画ファイル」は録画済み動画をその場で処理します（カメラ権限不要。BV100 やスマホの動画に）。
- モデルは初回にインターネットから読み込みます（`@mediapipe/tasks-vision@0.10.35` と Google のモデルファイル）。

**スマホ**: `http://<pi-ip>:8790/` ではカメラは使えません。「動画ファイル」のみ使えます。カメラを使うには HTTPS が必要で、Tailscale Serve が使えます（任意・未確認）:

```bash
# Pi（HTTPS 証明書が tailnet で有効になっている必要がある）
tailscale serve --bg --https=443 http://127.0.0.1:8790
# スマホのブラウザで https://pi4.<tailnet>.ts.net/ を開く
# 戻すとき: tailscale serve reset
```

### B. PC / thor の Python（`pc/producer_py.py`）

`pc/README.md` を参照。`hand_teleop` ディレクトリ全体を PC にコピーして使います。

### C. BV100（Blackview AI グラス）

公式の情報を見る限り **録画 → アプリ転送型**で、ライブ映像の出力（ライブプレビュー・RTSP・UVC）の記載がありません。充電も磁気ピンで、PC のカメラとしては使えない可能性が高いです。そのため **録画した動画を後から処理するソース** として扱います:

1. BV100 で手元を撮る → アプリでスマホ/PC に転送
2. 動画をブラウザの「動画ファイル」で開く、または `producer_py.py --source 動画.mp4 --speed 0.5`
3. 繰り返し使うなら `--dump landmarks.jsonl` で関節点を保存 → Pi で `tools/replay_landmarks.py`

実機で確認する項目は [docs/research.md](docs/research.md) §1 にあります（未着手）。

### D. Quest 3（WebXR ハンドトラッキング）

コントローラーもカメラも要りません。Quest のブラウザが手の関節を測り、このページはそれを Pi へ送ります。変換と安全策は Pi 側にあるので、ロボットの動き方は MediaPipe 版と同じです。指の角度は関節の実距離から出します。

WebXR は HTTPS でないと動きません。証明書を 1 回だけ作ります（Pi の `~/.config/hand_teleop/tls/` に置きます。リポジトリの外です）:

```bash
cd ~/robot/lerobot-soarm-amazinghand
.venv/bin/python local_tools/hand_teleop/tools/make_tls_cert.py
```

起動（まずはドライラン。実機のときは §2 の起動コマンドに、下の `--config` と証明書の 2 行を足します）:

```bash
cd ~/robot/lerobot-soarm-amazinghand
.venv/bin/python local_tools/hand_teleop/run_server.py \
  --robot none --control arm_hand \
  --config local_tools/hand_teleop/config/quest.yaml \
  --tls-cert ~/.config/hand_teleop/tls/cert.pem --tls-key ~/.config/hand_teleop/tls/key.pem
```

1. Quest の設定で手の追跡（Hand and body tracking）をオンにし、コントローラーを置きます。
2. Quest の **Meta Quest Browser** で、起動画面に表示された `https://<Pi の IP>:8790/xr` を開きます。
3. 証明書の警告が出たら受理します（自己署名のためです）。
4. 「AR で開始」を押します。開かないときは「VR で開始」を試します。
5. 両手をヘッドセットの前に出し、**動かす方ではない手を握ります**。握っている間だけ `engaged` になります。離すか、どちらかの手が見えなくなると、その場で保持します。
6. ヘッドセットを外すか Quest のメニューで終わります。外すとロボットは保持します。

- 追従が始まると上昇する音、外れると下降する音が鳴ります。
- **左手の手のひらを上に向けて親指と人差し指をつなぐと Quest のメニュー**になり、セッションが終わります。
- 腕の動きは頭の向き（左右のみ）を基準に見ます。見上げたり傾けたりしても、手は画像の中で動きません。
- 腕のゲインと符号は MediaPipe 版と同じ設定方法です（§4）。
- HTTPS で起動しているときは、PC のブラウザ用ページも `https://localhost:8790/` になります（SSH 転送では証明書の警告が出ます）。MediaPipe 版だけを使うときは `--tls-cert` と `--tls-key` を付けずに起動します。
- Quest が自己署名証明書のページでセッションを開けないときは、PC から USB で `adb reverse tcp:8790 tcp:8790` を実行し、Quest で `http://localhost:8790/xr` を開く方法があります（localhost は HTTPS が不要）。**この方法は未確認**です。

Quest なしで確かめる（合成の WebXR 関節。もう一方の手が 1 秒からグーになり、8 秒で開きます）:

```bash
.venv/bin/python local_tools/hand_teleop/tools/fake_xr_producer.py ws://127.0.0.1:8790/ws --release-at 8
# HTTPS で起動したサーバへは wss://127.0.0.1:8790/ws --insecure
```

**Quest 3 の実機ではまだ確認していません**（`docs/verification.md` §3）。

## 4. 調整（`config/default.yaml`）

**指**: `curl_angle_min` / `curl_angle_max` は「開」「閉」とみなす曲がり角です。閉じきるのに手前で止まるなら `curl_angle_max` を下げ、開いても少し閉じるなら `curl_angle_min` を上げます。

**腕**（1 軸ずつ確かめる）:

| 動き | 軸 | 関節 |
|---|---|---|
| 手のひらを左右に | `pan` | `shoulder_pan` |
| 手のひらを上下に | `lift` | `shoulder_lift` |
| カメラに近づく／遠ざかる | `reach` | `elbow_flex` |
| 手のひらを回転 | `roll` | `wrist_roll` |
| 手のひらを前後に傾ける | `pitch`（既定は無効） | `wrist_flex` |

1. 最初は対象の軸だけ `gain` を 30〜60 にして他を 0 にし、`--control arm_hand` で実機確認
2. 動く向きが逆なら `sign: -1`
3. 動きが小さすぎたら `gain` を上げる。行き過ぎたら `max_delta` を下げる

ENGAGE を押した瞬間の手の位置と腕の角度が基準になります（そこからの差分で動く）。追従中に手が見えなくなると保持し、再び見えると**その時の姿勢で基準を取り直す**ので腕は飛びません。

各設定が数式のどこに効くかは [docs/design.md](docs/design.md) §6 です。

## 5. 安全策

- **デッドマンスイッチ**: ENGAGE を押している間だけ動く。ブラウザのフォーカスが外れたら離した扱い
- **Quest のデッドマンスイッチ**: もう一方の手がグーの間だけ動く。ジェスチャーは 3 フレーム続いてから有効（`quest.engage_frames`）、解除は即時。両手が見えていないときは動かない（`xr.py`）
- **ウォッチドッグ**: 関節点が 0.3 秒途切れたら保持（`--stale-s`）
- **速度制限**: 腕は `max_relative_target`（既定 2）で 1 ティックの移動量を制限。指は平滑化 + 変化量上限
- **姿勢ごとの床避け** (2026-12-31 〜、`../floor_guard.py`): 実機 (`ForkSink`) は腕の目標を送る前に numpy の FK (`../robot_console/pose_fk_cache.json`) で調べ、腕・手の最低点が机から余裕 5 cm 未満になる目標は送らず前の目標を保持する (ログに warning)。サーボは全範囲なのでこれが床避け。今より低くなる目標だけを止めるので、余裕より低い姿勢からでも持ち上げられる。起動ログに "floor guard active" と出ること ("floor guard unavailable" なら守られていない)
- **ESTOP**: ブラウザの「停止」/ `Esc` / `S`、または `producer_py.py` の `Esc` / `S`。Pi のコンソールで Enter するまで再開しません。**トルクは切れません**（保持だけ）。トルクが切れるのは終了時です
- **producer の排他**: 同時に 1 台だけ。2 台目がつなぐと前の接続は切れます
- **送れないデータは無視**: 形式が不正なフレームは捨てて数を記録（`/state` で確認）
- ポートは **8790**（Wiki の 8765 は Web Remote と衝突するため）

## 6. 確認状況（2026-12-13・トルクなし）

**確認済み**: テスト 111 件 · ドライラン（追従・途切れ保持・手なし保持・ESTOP・不正フレーム排除・producer の排他）· ページの配信 · 記録ファイルのループ再生 · Quest 経路のドライラン（HTTPS、合成の WebXR 関節でグーによる追従・即時解除・途切れ保持・ESTOP）· ドライラン時のメモリ約 47MB（実機モードは torch 込みで約 0.4GB）

**未確認（ユーザー作業）**: **実機の動作**（指の向き・範囲、腕の符号・ゲイン）· **ブラウザでカメラを使った実際の追跡** · **`pc/producer_py.py` の MediaPipe 部分**（Pi では Python 版 MediaPipe が動きません。PC / thor での確認が必要）· **Quest 3 の実機**（自己署名証明書のページでセッションが開けるか、AR で手の追跡が使えるか、グーの閾値、関節の fps）

数値と再現コマンドは [docs/verification.md](docs/verification.md)、出典とライセンスは [docs/research.md](docs/research.md) §7 です。

Pi の空きメモリは約 0.7〜0.9GB です。実機モードは他の重い処理と併用しないでください。

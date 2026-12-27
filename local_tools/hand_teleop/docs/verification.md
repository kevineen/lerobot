# hand_teleop — 検証記録

最終確認: 2026-12-13（Quest 経路: §2 の 11〜17 · §3 の 7〜9 · §4-G）· それ以外は 2026-12-12 · 場所: Pi 4（アドレスは `hostname -I` で確認）· **トルクなし**

実機のトルクを入れる確認はまだ一度もしていません。下の「未確認」はユーザー作業です。
実機を動かす前の手順は `~/robot/so101-lab/docs/26_hand_tracking_teleop.md`（カメラ）と `docs/28_quest_hand_teleop.md`（Quest 3）、そのチェックリストです。

## 1. 環境

| 項目 | 値 |
|---|---|
| マシン | Raspberry Pi 4（aarch64）· Ubuntu 24.04.5 · kernel 6.8.0-1068-raspi · RAM 3.7GB · swap なし |
| 空きメモリ（計測時） | 約 0.88GB |
| SD カード | 117GB 中 32% 使用 |
| Python | フォークの `.venv`（3.10.13） |
| lerobot | 0.4.4（フォーク `xiehuangbao888/lerobot` の `soarm_amazinghand` ブランチ + ローカルブランチ `so102-amazinghand-local` の SO-102 対応コミット） |
| torch / numpy | 2.7.1 / 2.2.6 |
| aiohttp / pyyaml / rustypot | 3.14.5 / 6.0.4 / 1.16.0 |
| opencv | opencv-python-headless 4.12.0.88 |
| node（構文チェックのみ） | v24.20.0（`~/.nvm/versions/node/v24.20.0/bin/node`。既定の PATH には無い） |
| openssl（自己署名証明書の作成とテスト） | 3.0.13 |
| 無いもの | `ffmpeg` · `v4l2-ctl` · `libGL.so.1` · `libEGL.so.1` · mediapipe · websockets · pytest |

## 2. 確認済み（Pi 上・トルクなし）

| # | 項目 | 結果 | 再現 |
|---|---|---|---|
| 1 | 単体・結合テスト | **111 件 成功**（フル実行を 2 回連続で。所要 35〜58 秒） | §4-A |
| 2 | ブラウザ側スクリプトの構文 | 成功（`node --check`） | §4-B |
| 3 | ページの配信 | `GET /` と `GET /web/app.js` が 200 | §4-C |
| 4 | ドライラン（合成データ） | `engaged` で追従（受信 30fps）。`stale` → `no_hand` → 再び `engaged` → ESTOP で `disarmed` を確認 | §4-C |
| 5 | 不正フレーム | 3 件とも拒否し、`malformed: 3` を計上 | §4-C |
| 6 | 送信側の排他 | 2 台目がつなぐと 1 台目が閉じられる（テスト `test_pipeline.py`） | §4-A |
| 7 | ドライランのメモリ | サーバの RSS 約 47MB（torch を読み込まない） | §4-C |
| 8 | 実機クラスの生成 | 存在しないポートを指定して生成 → キャリブレーションを読み、ポートを開く段階で `OSError` で止まる（想定どおり）。import + 生成に **30.2 秒**、最大 RSS **約 408MB** | §4-D |
| 9 | 記録ファイルの再生 | `tools/replay_landmarks.py` のループ再生が 2 周目以降も 30.4fps で続いた | §4-E |
| 10 | ハードウェアの同定（PING のみ） | 下の表 | §4-F |
| 11 | WebXR 関節と MediaPipe の対応表 | 指先と手根骨の対応を関節名で照合（`test_xr.py`） | §4-A |
| 12 | 仮想カメラへの投影 | 合成した 21 点を WebXR 関節にして戻すと、手のひらの特徴量 5 つが小数第 4 位まで一致。頭の pitch・roll・yaw・位置を変えても同じ | §4-A |
| 13 | Quest のデッドマンスイッチ | 3 フレーム継続で有効、解除は即時、両手グーは無効、スイッチ側が消えたら解除、別の送信側は数え直し | §4-A · §4-G |
| 14 | HTTPS | 自己署名証明書で `/xr` · `/state` · WebSocket が応答。平文 HTTP は拒否 | §4-A · §4-G |
| 15 | Quest 経路のドライラン | 状態遷移は §4-G の表のとおり | §4-G |
| 16 | 既存の MediaPipe 経路（HTTP・`lm` フレーム） | 変更後も `engaged`、受信 29fps | §4-C |
| 17 | Quest ページのスクリプト | `node --check` が成功。**ブラウザでの動作は未確認** | §4-B |
| 18 | 証明書ツールの権限 | 作るフォルダは 0700、鍵は 0600。すでにある緩いフォルダ（777 で確認）も 0700 にする。上書きには `--force` が要る。自動テストには含めず、`/tmp` に対して手動で確認 | §4-G |

テストの内訳: `test_mapping.py`（角度・カール・腕の差分・設定の検証）· `test_wire.py`（形式・不正フレーム）· `test_pipeline.py`（状態機械・WebSocket・排他・ESTOP・再生）· `test_producer.py`（PC 用スクリプトの、MediaPipe によらない部分）· `test_wrist_layout.py`（手首のサーボ構成）· `test_xr.py`（関節の対応表・投影・ジェスチャー・`xr` フレームの受信・HTTPS、32 件）。

ハードウェア（2026-12-12 · PING のみ · トルク指令なし）:

| デバイス | by-id パス | 内容 |
|---|---|---|
| ハンド | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00`（ttyACM0） | STS3032 ×8（ID 1〜8）· 待機時の電圧 4.8〜5.2V |
| 腕 | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00`（ttyACM1） | SO-102（sts3235, sts3250, sts3250, sts3235, sts3215）· 12.4V |

キャリブレーション: `~/.cache/huggingface/lerobot/calibration/robots/so102_amazing_hand/amazing_hand_follower.json`（2026-12-11 作成）。リーダー腕のキャリブレーションは `so102_amazing_hand` 用にはありません（ハンドトラッキングでは使いません）。

実機モードで使うポートが他のプロセスに開かれていないこと: 計測時点で 8000 / 8765 / 8790 / 8870 のどれも待ち受けていませんでした（`ss -ltnp`）。

## 3. 未確認（ユーザー作業）

| # | 項目 | なぜ未確認か | 確認方法 |
|---|---|---|---|
| 1 | **実機の動作**（指の向き・範囲、腕の符号・ゲイン） | トルク ON はユーザー確認が必要（ラボの規則） | `--control hand` → `--control arm_hand`。手順は so101-lab `docs/26` |
| 2 | 実機の `connect()`（トルク ON・ハンドが開く・終了時に脱力） | 同上 | 同上 |
| 3 | **ブラウザでカメラを使った追跡** | Pi には画面もカメラ用のブラウザも無い。構文チェックと配信しか確認できない | PC から SSH 転送で `http://localhost:8790/` を開く |
| 4 | **`pc/producer_py.py` の MediaPipe 部分** | Pi では Python 版 MediaPipe が起動しない（§5） | PC / thor で `--source 0`。接続・再送・変換の部分はテスト済み |
| 5 | スマホでの HTTPS（Tailscale Serve） | 未実施 | 任意。README §3-A |
| 6 | BV100 の実機（ライブプレビューの有無、取り出し方法） | 実機未着手 | [research.md](research.md) §1 のチェックリスト |
| 7 | **Quest 3 実機でのセッション**（自己署名証明書のページで WebXR が始まるか） | Quest はユーザーが装着して操作する装置。Pi からは確認できない | so101-lab `docs/28` Step 1。開かなければ `adb reverse tcp:8790 tcp:8790` と `http://localhost:8790/xr` |
| 8 | **`immersive-ar`（パススルー）での手の追跡** | Meta の文書に AR セッションでの手の追跡の記載が無い | 同上。使えなければ「VR で開始」 |
| 9 | Quest 3 の関節の fps とグーの閾値（`quest.fist_ratio`） | 文献の精度は Quest 2 の計測。閾値は合成の手で決めた値 | 同上。`/state` の `lm fps` と、握った・開いたときの `state` で調整 |

## 4. 再現コマンド

すべて `~/robot/lerobot-soarm-amazinghand` で実行します。ロボットには何も接続しません。

**A. テスト**

```bash
.venv/bin/python -m unittest discover -s local_tools/hand_teleop/tests
```

**B. スクリプトの構文**

```bash
node --check local_tools/hand_teleop/web/app.js
node --check local_tools/hand_teleop/web/xr.js
```

**C. ドライラン（合成データ）**

```bash
# ターミナル 1（16 秒で自動終了）
.venv/bin/python local_tools/hand_teleop/run_server.py --robot none --control arm_hand --duration 16 --no-log --quiet
# ターミナル 2（13 秒）
.venv/bin/python local_tools/hand_teleop/tools/fake_producer.py ws://127.0.0.1:8790/ws \
  --duration 13 --engage-after 1 --pause-at 5 --pause-for 1 --no-hand-at 8 --no-hand-for 0.5 \
  --garbage-at 3 --estop-at 11
# ターミナル 3
curl -s http://127.0.0.1:8790/state
```

2026-12-12 の実行結果:

```text
t=  2.0s  server: engaged lm 30fps
        sent 3 malformed messages at t=3.0s  <- rejected by the server: malformed lm frame
t=  6.1s  server: stale    lm 1fps
t=  8.1s  server: no_hand  lm 29fps
t= 10.1s  server: engaged  lm 29fps
        sent ESTOP at t=11.0s
t= 12.2s  server: disarmed lm 29fps
done: 350 frames in 13.0s
/state: {"frames": 350, "malformed": 3, "out_of_order": 0, "replaced": 0, "estop": 1}
サーバの RSS: 47,668 kB
```

メモリの見方（動かしている間に）: `ps -o rss= -p $(pgrep -f "[r]un_server.py")`

**D. 実機クラスの生成（ポートは存在しないパス）**

```bash
/usr/bin/time -v .venv/bin/python -c '
from lerobot.robots.so_amazing_hand.so102_amazing_hand import SO102AmazingHandFollower, SO102AmazingHandFollowerConfig
SO102AmazingHandFollower(SO102AmazingHandFollowerConfig(
    port="/dev/nonexistent-arm", hand_port="/dev/nonexistent-hand",
    id="amazing_hand_follower", max_relative_target=2.0))'
```

存在しないパスならポートを開くところで `OSError: No such file or directory` で止まります。**実在するパスを渡すと、この時点でハンドのポートが開きます**（トルクはまだ入りません）。実在するパスでの実行はユーザーだけが行います。

**E. 記録ファイルの再生（ループ）**

本来の入力は PC 側で作った `producer_py.py --dump` の JSON lines です。Pi だけで確かめるときは、合成データで同じ形式のファイルを作ります。

```bash
# 1) 合成データ 3 秒分（30fps）を書き出す
.venv/bin/python - <<'EOF'
import json, sys
sys.path.insert(0, "local_tools/hand_teleop")
import numpy as np
from synth import synth_hand
from wire import hand_entry, lm_message

with open("/tmp/ht_synth.jsonl", "w") as f:
    for i in range(90):
        u = i / 89
        lm = synth_hand(curl={"index": u, "middle": u, "ring": u, "thumb": u}, palm=(0.3 + 0.4 * u, 0.5), aspect=640 / 480)
        f.write(json.dumps(lm_message([hand_entry(lm, "Right", 0.98, np.asarray(lm) * 0.1)], engage=True, src="synth", size=(640, 480), t=i * 1000 / 30)) + "\n")
EOF

# 2) ターミナル 1
.venv/bin/python local_tools/hand_teleop/run_server.py --robot none --control arm_hand --no-log --quiet
# 3) ターミナル 2（Ctrl+C で止める）
.venv/bin/python local_tools/hand_teleop/tools/replay_landmarks.py /tmp/ht_synth.jsonl ws://127.0.0.1:8790/ws --loop --engage always
rm /tmp/ht_synth.jsonl
```

2026-12-12 の実行結果: 2 秒ごとに 61 フレーム（約 30fps）。1 周 90 フレームなので 2 周目に入っても `engaged` が続き、`out_of_order: 0` でした。Ctrl+C では「中断しました」と出て終了し、サーバは `no_producer` に戻りました。

**F. ハードウェアの同定（PING のみ）**

```bash
ls -la /dev/serial/by-id/
.venv/bin/python local_tools/probe_ports.py     # 前回の作業で作ったスクリプト。PING だけ送り、トルクは触らない
ss -ltnp | grep -E ":(8000|8765|8790|8870) "      # 他の制御入口が止まっていることを確認
```

**G. Quest 経路のドライラン（HTTPS・合成の WebXR 関節）**

Quest もロボットも使いません。`tools/fake_xr_producer.py` が、もう一方の手をグーにした合成の WebXR 関節を 30fps で送ります（頭はゆっくり左右に動きます）。

```bash
# 証明書（1 回だけ。~/.config/hand_teleop/tls/ にできる。リポジトリの外）
.venv/bin/python local_tools/hand_teleop/tools/make_tls_cert.py
stat -c '%a %n' ~/.config/hand_teleop/tls ~/.config/hand_teleop/tls/key.pem    # 700 と 600
# ターミナル 1（20 秒で自動終了）
.venv/bin/python local_tools/hand_teleop/run_server.py --robot none --control arm_hand \
  --config local_tools/hand_teleop/config/quest.yaml --duration 20 --quiet \
  --tls-cert ~/.config/hand_teleop/tls/cert.pem --tls-key ~/.config/hand_teleop/tls/key.pem
# ターミナル 2（12 秒）
.venv/bin/python local_tools/hand_teleop/tools/fake_xr_producer.py wss://127.0.0.1:8790/ws --insecure \
  --duration 12 --switch-off-at 4 --switch-off-for 0.5 --release-at 6 --pause-at 8 --pause-for 0.6 \
  --garbage-at 3 --estop-at 10 --report-every 1
# ターミナル 3
curl -sk https://127.0.0.1:8790/state
curl -sk -o /dev/null -w "%{http_code}\n" https://127.0.0.1:8790/xr    # 200
curl -s  -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8790/state  # 000（平文は拒否）
```

2026-12-13 の実行結果。状態遷移はサーバの CSV ログ（`local_tools/logs/hand_teleop_20261213_010318.csv`）から読み、時刻は送信側の秒数に換算しました。

| 送信側の時刻 | 起こったこと | サーバの状態 |
|---|---|---|
| 1.06 s | もう一方の手がグーになる（指定 1.0 s から 3 フレーム） | `engaged` |
| 3.0 s | 不正なメッセージ 3 つ | `malformed: 3`。状態は変わらない |
| 3.96 s | グーの手が見えなくなる（指定 4.0 s。換算の誤差は ±0.05 秒） | `idle`（即時） |
| 4.55 s | グーの手が戻る（指定 4.5 s から 3 フレーム） | `engaged` |
| 5.97 s | グーを開く（指定 6.0 s） | `idle`（即時） |
| 8.23 s | フレームが途切れる（指定 8.0 s から） | `stale`（約 0.3 秒のウォッチドッグ） |
| 8.60 s | フレームが再開する（指定 8.6 s） | `idle` |
| 10.00 s | ESTOP（指定 10.0 s） | `disarmed` |

そのほか: 受信 29fps · 制御ループ 29.3 回/秒 · `out_of_order: 0` · 追従中の手の位置 `palm_x` は 0.35〜0.75 を往復（頭が ±0.3 rad 動いても画像の中の手は動かない）· サーバの RSS 47,952 kB（HTTPS あり）。

## 5. Pi で起きたこと（記録）

| できなかったこと | 状況 | 対応 |
|---|---|---|
| Pi で Python 版 MediaPipe を動かす | mediapipe 0.10 系に aarch64 用の wheel が無い（uv の表示）。1.4.0 は import できるが起動時に `libEGL.so.1` が無くて落ちる。opencv-contrib は `libGL.so.1` が無いと落ちる | Pi では推論しない。ブラウザ / PC で推論して関節点を送る |
| `producer_py.py` の MediaPipe 部分を Pi で確認 | 同上 | MediaPipe に依存しない部分だけテストした |
| リプレイをループさせたら 2 周目が捨てられた | 同じタイムスタンプを再送したため、サーバが「古いフレーム」と判断した | 再送側でタイムスタンプを付け直す。`out_of_order` の回数を `/state` に出すようにした |
| `replay_landmarks.py` を Ctrl+C で止めると Traceback が出た | 割り込みがイベントループの `select()` に当たり、コルーチン内の `except KeyboardInterrupt` に届かない | `main()` で受けて「中断しました」で終了するようにした（2026-12-12）。再現 §4-E |
| 一時的な検証環境の後片付け | mediapipe / opencv-contrib の wheel（268MB）を uv のキャッシュに追加した | 削除済み。Pi の venv に mediapipe は入っていない |
| 既存テスト `test_websocket_scenario` が 1 回だけ失敗（2026-12-13） | フル実行中に負荷（load average 3.5）がかかったとき、置き換えられた送信側の切断コードが 4001 でなく 1006 になった | 単独 5 回・フル 2 回の再実行では再現しませんでした。テストは変更していません。タイミングによる既存のばらつきです |
| テストで見つかった: 別の送信側の最初のフレーム | ジェスチャーの数を変換のあとにリセットしていたため、前の送信側の数のまま追従を始めることがあった | ロック内で「リセット、順序の判定、変換」の順にした（`landmark_server._accept_xr`）。順序乱れで捨てるフレームは数に入らない |
| `t` が数でないフレーム | 従来は比較の箇所で `TypeError` になり、その接続が切れていた | `malformed` として数えて捨てる（`landmark_server._t_sent_of`） |

Pi の空きメモリは約 0.7〜0.9GB です。実機モード（約 0.4GB）は他の重い処理と併用しないでください。`~/.cache/uv` は 22GB 以上あります（この作業以前からの分が大半）。

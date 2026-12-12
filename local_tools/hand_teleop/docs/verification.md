# hand_teleop — 検証記録

最終確認: 2026-12-12 · 場所: Pi 4（アドレスは `hostname -I` で確認）· **トルクなし**

実機のトルクを入れる確認はまだ一度もしていません。下の「未確認」はユーザー作業です。
実機を動かす前の手順は `~/robot/so101-lab/docs/26_hand_tracking_teleop.md` とそのチェックリストです。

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
| node（構文チェックのみ） | v24.20.0 |
| 無いもの | `ffmpeg` · `v4l2-ctl` · `libGL.so.1` · `libEGL.so.1` · mediapipe · websockets · pytest |

## 2. 確認済み（Pi 上・トルクなし）

| # | 項目 | 結果 | 再現 |
|---|---|---|---|
| 1 | 単体・結合テスト | **72 件 成功**（0.35 秒） | §4-A |
| 2 | ブラウザ側スクリプトの構文 | 成功（`node --check`） | §4-B |
| 3 | ページの配信 | `GET /` と `GET /web/app.js` が 200 | §4-C |
| 4 | ドライラン（合成データ） | `engaged` で追従（受信 30fps）。`stale` → `no_hand` → 再び `engaged` → ESTOP で `disarmed` を確認 | §4-C |
| 5 | 不正フレーム | 3 件とも拒否し、`malformed: 3` を計上 | §4-C |
| 6 | 送信側の排他 | 2 台目がつなぐと 1 台目が閉じられる（テスト `test_pipeline.py`） | §4-A |
| 7 | ドライランのメモリ | サーバの RSS 約 47MB（torch を読み込まない） | §4-C |
| 8 | 実機クラスの生成 | 存在しないポートを指定して生成 → キャリブレーションを読み、ポートを開く段階で `OSError` で止まる（想定どおり）。import + 生成に **30.2 秒**、最大 RSS **約 408MB** | §4-D |
| 9 | 記録ファイルの再生 | `tools/replay_landmarks.py` のループ再生が 2 周目以降も 30.4fps で続いた | §4-E |
| 10 | ハードウェアの同定（PING のみ） | 下の表 | §4-F |

テストの内訳: `test_mapping.py`（角度・カール・腕の差分・設定の検証）· `test_wire.py`（形式・不正フレーム）· `test_pipeline.py`（状態機械・WebSocket・排他・ESTOP・再生）· `test_producer.py`（PC 用スクリプトの、MediaPipe によらない部分）。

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

## 4. 再現コマンド

すべて `~/robot/lerobot-soarm-amazinghand` で実行します。ロボットには何も接続しません。

**A. テスト**

```bash
.venv/bin/python -m unittest discover -s local_tools/hand_teleop/tests
```

**B. スクリプトの構文**

```bash
node --check local_tools/hand_teleop/web/app.js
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

## 5. Pi で起きたこと（記録）

| できなかったこと | 状況 | 対応 |
|---|---|---|
| Pi で Python 版 MediaPipe を動かす | mediapipe 0.10 系に aarch64 用の wheel が無い（uv の表示）。1.4.0 は import できるが起動時に `libEGL.so.1` が無くて落ちる。opencv-contrib は `libGL.so.1` が無いと落ちる | Pi では推論しない。ブラウザ / PC で推論して関節点を送る |
| `producer_py.py` の MediaPipe 部分を Pi で確認 | 同上 | MediaPipe に依存しない部分だけテストした |
| リプレイをループさせたら 2 周目が捨てられた | 同じタイムスタンプを再送したため、サーバが「古いフレーム」と判断した | 再送側でタイムスタンプを付け直す。`out_of_order` の回数を `/state` に出すようにした |
| `replay_landmarks.py` を Ctrl+C で止めると Traceback が出た | 割り込みがイベントループの `select()` に当たり、コルーチン内の `except KeyboardInterrupt` に届かない | `main()` で受けて「中断しました」で終了するようにした（2026-12-12）。再現 §4-E |
| 一時的な検証環境の後片付け | mediapipe / opencv-contrib の wheel（268MB）を uv のキャッシュに追加した | 削除済み。Pi の venv に mediapipe は入っていない |

Pi の空きメモリは約 0.7〜0.9GB です。実機モード（約 0.4GB）は他の重い処理と併用しないでください。`~/.cache/uv` は 22GB 以上あります（この作業以前からの分が大半）。

# ホーム姿勢の記録・メモ (SO-102 + AmazingHand)

2026-12-12 の支持テスト (`local_tools/arm_support_test.py`) で良いと確認されたホーム姿勢。
手が空中にあり台・親指との接触がなく、この姿勢でのハンド全指の開閉が成功
(最大指誤差 2.7°)。支持テストも PASS (沈み込み 0.5° / ピーク負荷 5%)。

## 値 (raw counts = サーボの homing 後の値)

| 関節 | ID | raw | deg (raw/4096*360) |
|---|---|---|---|
| shoulder_pan | 1 | 2086 | +183.3 |
| shoulder_lift | 2 | 2783 | +244.6 |
| elbow_flex | 3 | 1321 | +116.1 |
| wrist_flex | 4 | 785 | +69.0 |
| wrist_roll | 5 | 2204 | +193.7 |

機械可読版は同じフォルダの `home_pose.json`。

## 使い方

```bash
cd ~/robot/lerobot-soarm-amazinghand
.venv/bin/python local_tools/arm_support_test.py \
  --home-file local_tools/config/home_pose.json
```

- `--home-file` を付けると、home フェーズで相対的な持ち上げの代わりにこの絶対姿勢へ移行する
  (lift / elbow / wrist のみ適用。pan / roll はテストでは一切動かさない)
- **raw 値はサーボ内の homing_offset に依存**。`calibrate_arm.py` でキャリブレーションを
  やり直したら無効になるので、この記録も取り直すこと

## 参考: その上のテスト姿勢 (同じ実行内)

| フェーズ | elbow_flex | 備考 |
|---|---|---|
| stage 1 (+12°) | 1458 (+128.2°) | 8 秒保持 OK |
| stage 2 (さらに +12°) | 1595 (+140.2°) | 8 秒保持 OK、負荷 5% |

lift は 2783 (可動域端 −60 のクランプ値)、wrist は 785 (同) のため、これ以上の上げは
クランプで効かなかった。折りたたみ側から大きく上げるときは elbow の伸展が担う。

## 前提知識 (2026-12-12 実機確認)

- 各軸の「上」方向: shoulder_lift **+** / elbow_flex **+** (伸展) / wrist_flex **−**。
  `Present_Load` の符号からの方向推定は不可 — 手が台に接触していると符号が接触力に
  汚染されて逆になる (2026-12-12 朝に実際に事故った)
- wrist_roll (ID 5) はキャリブレーション上フル回転だが **物理制限がある** (ハンド取り付け部)。
  テストでは動かさず、`ramp()` が動かそうとしたら拒否する
- 終了時はホームへ戻った後、**開始時の位置まで下ろしてから**トルクOFF
  (関節が何かに載ったら追跡誤差で検出して押し込み停止)

## 出典

- CSV: `local_tools/logs/arm_support_test_20261212_034233.csv` (phase `baseline` / `settle` の goal 列)
- 動画: `local_tools/logs/support_test_20261212_0410.mp4` (640x480, 約2倍スロー)

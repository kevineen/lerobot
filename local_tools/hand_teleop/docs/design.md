# hand_teleop — 設計

| 文書 | 内容 |
|---|---|
| [../README.md](../README.md) | 使い方（起動コマンド・映像ソース・調整） |
| 本文 | 仕組み（構成、状態遷移、メッセージ形式、マッピング、安全策） |
| [verification.md](verification.md) | 確認できていること・できていないことと、再現コマンド |
| [research.md](research.md) | 調査メモ（BV100、MediaPipe、SuperDex、Quest 3、入力方式の商用比較） |

ラボ側の手順書と独占ルールは `~/robot/so101-lab/docs/26_hand_tracking_teleop.md` にあります。実行コマンドはそちらと README が正で、本文は仕組みの説明だけを担います。

## 1. ねらいと境界

| 項目 | 内容 |
|---|---|
| やること | カメラに映した手の 21 関節点、または Quest 3 が測った手の 25 関節から、指 4 本（AmazingHand）と腕 5 軸（SO-102）の目標を作る |
| やらないこと | 腕の位置 IK（手の空間位置に腕先端を合わせる）、指の開閉（外転・内転）、録画（`lerobot-record`）との接続、VR 内への描画（AR のパススルーで実機を見る）、Meta SDK の利用 |
| 変更しないもの | フォークの `src/`、`~/robot/lerobot`、`AmazingHand/`。このツールは `local_tools/hand_teleop/` だけで完結する |

土台は Seeed Wiki の「MediaPipe Hand Tracking Demo」（指だけ）です。そこに腕の操作と安全策を足しました。

## 2. 構成

```text
入力                      認識・変換の場所                      Pi 4（ポート 8790）                     実機
PC の Web カメラ   ─┐
PC/thor のカメラ    ├─ web/index.html （ブラウザ）  ─┐
スマホの録画        │                                 ├─ WebSocket ─→ landmark_server.py ─┐
BV100 の録画       └─ pc/producer_py.py （Python） ─┘   関節点 (wire.py)                   ├→ teleop.py ─→ robot_io.py ─→ SO-102 腕
Quest 3 のブラウザ ─── web/xr.html （WebXR）────────┘   （Quest は xr.py が 21 点へ変換）    ┘   30Hz         mapping.py     AmazingHand
                                                    （Pi に MediaPipe は不要）
```

Pi は映像を見ません。送られてきた関節点（ランドマーク）だけを扱うので、Pi に MediaPipe を入れなくてすみます（Pi では動かない事情は [research.md](research.md) §2）。Quest 3 のときも同じです。ページは測った関節を送るだけで、Pi が 21 点へ変えます。

| ファイル | 役割 | 外部依存 |
|---|---|---|
| `run_server.py` | 本体。制御ループ（30Hz）、コンソール、CSV ログ、ESTOP。HTTPS で出すときは `--tls-cert` / `--tls-key` | aiohttp · pyyaml · `lerobot.utils.robot_utils.precise_sleep` |
| `landmark_server.py` | Web / WebSocket サーバ。最新フレームを 1 つだけ保持 | aiohttp |
| `wire.py` | メッセージ形式。送受信の両側がこれに合わせる | numpy |
| `xr.py` | Quest の WebXR 関節（25 個）を 21 点へ変換し、デッドマンスイッチ（もう一方の手のグー）を判定する（純関数） | numpy |
| `teleop.py` | 状態機械。1 ティックごとに「追従するか、保持するか」を決める | numpy |
| `mapping.py` | 関節点 → 指カール・手のひら特徴 → 関節目標（純関数） | numpy |
| `robot_io.py` | ロボット接続。`none`（ドライラン）/ `so102_amazing_hand`（実機） | 実機モードのみ lerobot |
| `synth.py` | テスト用の合成ランドマーク（MediaPipe 形式と WebXR 形式） | numpy |
| `web/index.html` `web/app.js` | ブラウザ側の送信側。MediaPipe はブラウザで動く | `@mediapipe/tasks-vision`（CDN） |
| `web/xr.html` `web/xr.js` | Quest 3 のブラウザで開く送信側。WebXR の関節と頭の姿勢を送るだけ | なし（Web 標準の API のみ） |
| `pc/producer_py.py` | PC / thor 用の送信側 | mediapipe · opencv · websockets · pynput |
| `tools/fake_producer.py` | カメラなしで試すための合成データ | aiohttp |
| `tools/fake_xr_producer.py` | Quest なしで試すための合成 WebXR 関節 | aiohttp |
| `tools/make_tls_cert.py` | Quest 用の自己署名証明書を `~/.config/hand_teleop/tls/` に作る | openssl |
| `tools/replay_landmarks.py` | 記録した関節点列を Pi から再送 | aiohttp |
| `config/default.yaml` | ゲイン・符号・角度範囲 | — |
| `config/quest.yaml` | Quest 用。`curl_source: world` と `quest:`（スイッチと仮想カメラの設定） | — |

**torch と lerobot を読み込むのは実機モードだけ**です。`run_server.py` は起動時に `lerobot.utils.robot_utils` だけを import し、実機クラスと torch は `--robot so102_amazing_hand` の `ForkSink.connect()` で初めて読み込みます。ドライランのメモリは約 47MB です。

## 3. 起動から停止まで

実機モード（`--robot so102_amazing_hand`）の流れです。

| 段階 | 起こること | ロボットの状態 |
|---|---|---|
| 1. 起動 | WebSocket サーバがポート 8790 で待ち受ける | 変化なし |
| 2. `connect()` | lerobot を import し（Pi 4 で約 30 秒）、実機クラスを生成する。**この時点でハンドのシリアルポートを開く** | まだトルク OFF |
| 3. `robot.connect()` | モータを設定し、トルクを ON にし、ハンドを開く | 腕は今の姿勢を保持、ハンドが開く |
| 4. 待ち受け | 状態は `disarmed`。Pi のコンソールで Enter を押すまで動かない | 保持 |
| 5. Enter | 状態は `idle`（送信側がつながるまで `no_producer`） | 保持 |
| 6. ENGAGE 長押し | 状態は `engaged`。押した瞬間の手の位置と腕の角度を基準にして追従 | 指と腕が動く |
| 7. ENGAGE を離す / 手が見えなくなる | `idle` / `stale` / `no_hand` に戻り、**コマンドを送らない** | 最後の目標を保持 |
| 8. ESTOP / `x` | `disarmed`。Enter を押すまで再開しない | 保持（トルクは ON のまま） |
| 9. `q` / Ctrl+C | `disconnect()`。トルク OFF、ポートを閉じる | **腕が脱力する** |

ドライラン（`--robot none`）は段階 2・3 を飛ばし、対話ターミナルなら同じ鍵操作、非対話なら最初から有効です。

## 4. 状態機械

`teleop.py` が 1 ティック（1/30 秒）ごとに判定します。上から順に最初に当てはまったものになります。

| 状態 | 条件 | ロボットへの指示 |
|---|---|---|
| `disarmed` | 起動直後（実機）、ESTOP のあと、`x` を押したあと | なし（保持） |
| `no_producer` | 送信側がつながっていない | なし |
| `stale` | 最新の関節点が `--stale-s`（既定 0.3 秒）より古い | なし |
| `no_hand` | 送信側は生きているが、手が見えていない（`--hand` で指定した左右の手が無い場合も） | なし |
| `idle` | 手は見えているが、ENGAGE が押されていない | なし |
| `engaged` | 手が見えていて、ENGAGE が押されている | 指 + 腕に目標を送る |

「保持」はサーボに何も送らないことです。トルクが ON の間は、各サーボが最後の目標位置を保ちます。

`engaged` 以外では腕の基準を捨てます。次に `engaged` になった瞬間に、その時の手の位置とロボットの現在角度をあらためて基準にするので、追従の再開時に腕が飛びません。

Quest 3 のページは `engage` を送りません。`xr.py` がもう一方の手のジェスチャーからスイッチを決め、追従対象の手だけを渡します（§5）。

## 5. メッセージ形式（`wire.py`）

送信側 → Pi（WebSocket のテキストフレーム、JSON）:

```json
{"type": "lm", "t": 1733900000123, "src": "browser", "engage": false,
 "hands": [{"h": "Right", "s": 0.98, "lm": [[0.5, 0.5, 0.0], "... 21 点"], "w": [["..."]]}],
 "size": [640, 480]}
```

| フィールド | 内容 |
|---|---|
| `t` | 送信側の時計（ミリ秒）。同じ送信側からの古いフレームを捨てるためだけに使う |
| `src` | 送信側の名前。記録用 |
| `engage` | デッドマンスイッチ。`true` の間だけ動く |
| `hands` | 見つかった手の配列。空配列は「手が見えない」 |
| `h` | `"Right"` / `"Left"`（モデルの判定） |
| `s` | 信頼度 |
| `lm` | 正規化ランドマーク 21 点 `[x, y, z]`。x, y は画像の幅・高さに対する割合、z は手首基準の相対値 |
| `w` | 任意。world ランドマーク 21 点（メートル、手中心） |
| `size` | 任意。画像の `[幅, 高さ]`。縦横比の補正に使う |

Quest 3 のページ（`web/xr.js`）だけは、この形を作らずに測ったものをそのまま送ります。`xr.py` が上と同じ形に変えてから、他の送信側と同じ経路へ流します。

```json
{"type": "xr", "t": 1734000000123, "src": "quest", "mode": "ar",
 "view": [px, py, pz, qx, qy, qz, qw],
 "hands": [{"h": "right", "j": [[x, y, z], null, "... 25 点"]}]}
```

| フィールド | 内容 |
|---|---|
| `view` | ヘッドセットの位置（メートル）と姿勢（クォータニオン x, y, z, w）。XR の `local-floor` 空間 |
| `hands` | 追跡できている手。`h` は `"right"` / `"left"` |
| `j` | WebXR Hand Input 仕様の順の 25 関節（メートル）。追跡できていない関節は `null` |

変換の規則 (`xr.py`):

- **並び**: WebXR は手首、親指 4、各指 5（手根骨から指先）の順です。MediaPipe には手根骨の点がないため、指先の番号が 1 つずつずれます（人差し指の先端は WebXR の 9 番、MediaPipe の 8 番）。`XR_JOINT_OF_LANDMARK` が対応表です。
- **正規化ランドマーク**: ヘッドセットに仮想のカメラを置き、頭の向きのうち左右（yaw）だけに追従させます。見上げたり傾げたりしても、手は画像の中で動きません。画角は `quest.hfov_deg`、画像は 640×480 です。手首が頭より後ろにある手と、0.15 m 未満に近い手は「見えない」扱いになります。
- **world ランドマーク**: 手の中心を原点にしたメートル座標です。`curl_source: world` のとき、指の角度はここから出ます。
- **デッドマンスイッチ** (`quest.engage`):
  - `other_fist`（既定）: 両手が見えていて、どちらか 1 手だけがグーのとき、もう一方の手が追従対象になります。グーは「4 本の指先から手のひら中心までの平均距離が、手首から手のひら中心までの `quest.fist_ratio` 倍以下」。`quest.engage_frames` フレーム続いてから有効になります。離す、どちらかの手が見えなくなる、両手グーのいずれでも即座に解除です。
  - `other_pinch`: 同じ規則で、親指の先と人差し指の先が `quest.pinch_m` 未満をピンチとみなします。
  - `off`: スイッチに触れません。別の装置が `control` メッセージを送ります。
- 別の送信側がつなぐと、ジェスチャーの数え直しをします。順序乱れで捨てるフレームは数に入りません。

ほかに次の制御メッセージがあります。

| メッセージ | 意味 |
|---|---|
| `{"type": "control", "engage": false}` | フレームなしでスイッチだけを切る（ボタンを離した瞬間など） |
| `{"type": "estop"}` | 保持。Pi のコンソールで Enter を押すまで再開しない |
| `{"type": "ping"}` | 生存確認（`pong` が返る） |

Pi → 送信側:

| メッセージ | 内容 |
|---|---|
| `{"type": "status", ...}` | 1 秒間に 10 回。`state` `armed` `control` `lm_fps` `age_ms` と、`palm` `curls` `targets` `arm_sent` `fingers_sent`（追従中のみ） |
| `{"type": "reject", "reason": "..."}` | 受け取った `lm` フレームが不正だった |
| `{"type": "pong"}` | `ping` への応答 |

**不正なフレームは捨てます**。`hands` が無い、点数が 21 でない、値が数でない・無限・±2 を超える、`w` が壊れている、`size` が 2 要素でない、いずれかだと `lm` は捨てられ、`malformed` の回数が 1 増えます（`GET /state` で見えます）。

**送信側は同時に 1 台**です。2 台目がつなぐと、先につながっていた接続はコード 4001 で閉じられます。

HTTP のエンドポイント:

| エンドポイント | 内容 |
|---|---|
| `GET /` | `web/index.html`（ブラウザ側のページ） |
| `GET /xr` | `web/xr.html`（Quest 3 のページ。WebXR は HTTPS が必要） |
| `GET /web/...` | ページのスクリプト |
| `GET /state` | 状態と回数の JSON。別ターミナルやスマホからの確認用 |
| `WS /ws` | 関節点を受け取る |

## 6. マッピング（`mapping.py`）

### 指

指ごとに「曲がり角」を求め、0（開）〜 1（閉）にします。式は Seeed Wiki のデモと同じです。

```text
曲がり角 = 180 − ∠(手首, MCP, 指先)          … 親指だけは ∠(2, IP, 先端)
カール   = clamp((曲がり角 − angle_min) / (angle_max − angle_min), 0, 1)
```

| 指 | 使う 3 点 | 対応するサーボ |
|---|---|---|
| index | 0, 5, 8 | 1, 2 |
| middle | 0, 9, 12 | 3, 4 |
| ring | 0, 13, 16 | 5, 6 |
| thumb | 2, 3, 4 | 7, 8 |

- 既定は `angle_min` 20°、`angle_max` 160°（`config/default.yaml` の `curl_angle_min` / `curl_angle_max`）。
- 正規化ランドマークは x・z が画像の幅、y が画像の高さで基準化されています。そのまま角度を出すと縦長に歪むため、`size` の縦横比で x・z を引き伸ばしてから角度を求めます（`size` が無ければ補正なし）。world ランドマークはメートルなので補正しません。
- `curl_source: world` にすると world ランドマークから角度を求めます（送信側が `w` を付けている場合のみ。無ければ `lm` に戻ります）。Quest は `config/quest.yaml` でこちらを使います。
- 手のひら（腕の入力）は、`curl_source` に関係なく常に正規化ランドマークから取ります。world ランドマークは手中心の座標で、位置を持っていないためです。
- カールは時定数 0.08 秒のローパスと、1 ティックあたり最大 0.12 の変化量上限を通します（`smooth_tau_s` / `max_step`）。

サーボの角度はフォークの開閉姿勢の間を補間します（`robot_io.py` の `move_fingers`）:

```text
angle[i] = Open[i] + カール[指] × (Close[i] − Open[i])      i = 0..7
speed[i] = MaxSpeed + カール[指] × (CloseSpeed[i] − MaxSpeed)
```

### 腕

腕は**デルタ方式**です。ENGAGE を押した瞬間を基準にして、そこからの手の動きを関節の差分にします。手の空間位置と腕先端を一致させる IK ではありません。

```text
手のひら中心 = 点 0, 5, 9, 13, 17 の平均            → x, y（画像の割合）
手の大きさ   = 手首(0) から中指 MCP(9) までの距離   → scale（正方形に補正した後）
roll         = 人差指 MCP(5) → 小指 MCP(17) の方向  → atan2
pitch        = 手首 → 中指 MCP のベクトルが画像面から持ち上がる角

関節目標 = clamp( q0 + clamp(sign × gain × deadzone(現在 − 基準), ±max_delta), −100, +100 )
```

| 軸 | 手の動き | 入力単位 | 関節 | 既定の gain / max_delta / deadzone |
|---|---|---|---|---|
| `pan` | 手のひらを左右に | 画像幅の割合 | `shoulder_pan` | 120 / 40 / 0.01 |
| `lift` | 手のひらを上下に | 画像高さの割合 | `shoulder_lift` | 120 / 30 / 0.01 |
| `reach` | カメラに近づく（大きく見える）/ 遠ざかる | scale の比 − 1 | `elbow_flex` | 120 / 30 / 0.02 |
| `pitch` | 手のひらを前後に傾ける | rad | `wrist_flex` | **0（無効）** / 20 / 0.05 |
| `roll` | 手のひらを回転 | rad | `wrist_roll` | 35 / 40 / 0.03 |

- `q0` は ENGAGE の瞬間のロボットの現在角度です（`get_observation` で読む）。
- `gain` は「入力 1 あたりの関節単位」（関節は −100〜100）。`sign: -1` で向きが反転します。
- `max_delta` は基準角度からの最大のずれです。
- 目標は時定数 0.10 秒のローパスを通します（`smooth_tau_s`）。
- 既定の符号・ゲインは実機で確認していません。1 軸ずつ確かめる手順は README の §4 です。

## 7. 安全策

| 安全策 | 動き | 実装箇所 |
|---|---|---|
| デッドマンスイッチ | ENGAGE を押している間だけ動く。離すと保持 | `teleop.py`（`engage` が false なら `idle`） |
| ウォッチドッグ | 関節点が 0.3 秒途切れたら保持 | `teleop.py`（`stale`） |
| 基準の取り直し | 追従のたびに基準を取り直すので、再開時に飛ばない | `ArmDeltaMapper.reset()` / `engage()` |
| 腕の速度制限 | 1 ティックの関節移動量を制限 | `--max-relative-target`（既定 2）→ lerobot の `ensure_safe_goal_position` |
| 指の平滑化 | 急な検出の変化で手が弾かない | `FingerSmoother` |
| 有効化の確認 | 実機は Pi のコンソールで Enter を押すまで動かない。非対話ターミナルでは起動しない | `run_server.py` `console()` |
| ESTOP | 送信側の「停止」/ `Esc` / `S` で保持。Enter まで再開しない | `landmark_server.take_estop()` |
| 送信側の排他 | 同時に 1 台。2 台目で前の接続が切れる | `landmark_server._websocket()` |
| 不正フレームの排除 | 形式がおかしいフレームは捨てて数える | `wire.parse_frame()` |
| 差分の上限 | 各軸 `max_delta`、全体を −100〜100 に制限 | `mapping.py` |
| バス復旧 | 書き込みが 1 回失敗したらポートフラグを落として 1 回だけやり直す | `robot_io._with_bus_recovery()` |
| ブラウザのフォーカス | ウィンドウからフォーカスが外れたら離した扱い | `web/app.js` |
| Quest のデッドマンスイッチ | もう一方の手のグー。3 フレーム続いてから有効、解除は即時。両手が見えていないと動かない | `xr.py`（`XrConverter.convert`）· `landmark_server._accept_xr` |
| Quest ページ | セッションの終了、ページが見えなくなったとき、切断時に `engage: false` を送る。ヘッドセットの追跡が落ちたらフレームを送らない | `web/xr.js` |

ESTOP と `x` は**トルクを切りません**。保持するだけです。トルクが切れるのは `q` / Ctrl+C / SIGTERM で終了したときです（腕が脱力します）。

## 8. ログ

既定で `local_tools/logs/hand_teleop_<日付_時刻>.csv` に 1 ティックごとの行を書きます（`--no-log` で止められます）。

| 列 | 内容 |
|---|---|
| `t_s` `state` `src` `lm_age_ms` | 経過秒数、状態、送信側、関節点の古さ |
| `palm_x` `palm_y` `scale` `roll` `pitch` | 手のひらの特徴量 |
| `curl_*` | 平滑化のあとの指カール（index, middle, ring, thumb） |
| `target_*` | 関節目標（速度制限の前） |
| `sent_*` | ロボットが受け付けた関節目標（速度制限のあと） |
| `finger_*` | ハンドに送ったカール |

追従していない間は空欄になります。符号やゲインを調整するときは、`palm_*` の動きと `sent_*` の動きを見比べます。

## 9. 制限と拡張

- 腕は差分方式なので、手が画面の外に出ると追従できません。広い範囲を動かすには、ENGAGE を離して手を戻し、また押します（クラッチ操作）。
- 指は曲げ伸ばしのみです。親指の開閉や指の広げ縮めは動きません。
- 手の甲・手のひらの区別（画像が鏡像かどうか）は MediaPipe の判定に任せています。`--hand right` / `left` で追従する手を限定できます。
- Quest 3 の送信側は §5 の `xr` フレームで送り、`xr.py` が 21 点へ変換します（2026-12-13）。他の送信側を足すには、`lm` フレームを MediaPipe と同じ並びで送るだけですみます。
- Quest 3 は実機では未確認です（[verification.md](verification.md) §3）。自己署名証明書のページでセッションが開けるか、`immersive-ar` で手の追跡が使えるかは実機で決まります。グーの閾値 `quest.fist_ratio` も実機で調整します。
- 両腕（2 台）にはこのままでは使えません。デッドマンスイッチに両手を使っているためです。
- 腕は差分方式のままです。実距離の手首姿勢は Pi に届いているので、位置 IK への拡張はできます。

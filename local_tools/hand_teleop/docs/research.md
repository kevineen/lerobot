# hand_teleop — 調査メモ

調査日: 2026-12-12（§1〜§7）· 2026-12-13（§4 の追加調査と §9）。出典は末尾の §8。ライセンスは GitHub API と PyPI で照会しました（Seeed Wiki の記事のみ表記なし）。

「確認」は資料や実機で確かめたこと、「評価」はそれに基づく判断で、動かして確かめたものではありません。

## 1. BV100（Blackview AI グラス）

| 項目 | 内容 | 根拠 |
|---|---|---|
| 映像 | 8MP（3264×2448）· 動画は 1200P（1920×1080）30fps | レビュー記事（公式ブログも「最大 1200P」と記載） |
| 録画 | 1 クリップ既定 3 分・最長 12 分 · 連続録画約 40 分（220mAh） | レビュー記事（連続録画は公式ブログも「約 40 分」と記載） |
| 転送 | Wi-Fi（ファイル転送用）でアプリ「Hey Cyan」経由。内部ストレージ 32GB | レビュー記事 |
| 充電・接続 | 磁気ピン（pogo pin、Type-C ケーブル）。USB データ接続の記載なし | レビュー記事 |
| ライブ映像 | ライブプレビュー・RTSP・UVC の記載が **見つからない** | 公式ブログとレビュー記事を検索（"preview" の記載 0 件） |

**評価**: BV100 は「撮って後から転送する」タイプで、PC の Web カメラとしては使えない見込みです。本ツールでは **録画した動画を後から処理するソース** として扱います（ブラウザの「動画ファイル」、または `pc/producer_py.py --source 動画.mp4`）。

**実機で確認すること**（チェックリスト）:

- [ ] Hey Cyan アプリにカメラのライブプレビューがあるか
- [ ] 磁気ケーブルで PC / Pi につなぐと認識されるか（Pi なら `lsusb`、`dmesg | tail -20`、`lsblk`）→ 充電のみか
- [ ] 動画ファイルの形式（解像度・fps・コンテナ）と取り出し方法（アプリ経由 / USB）
- [ ] 1 クリップの長さと連続録画時間が上の表どおりか

ライブプレビューがあれば「スマホ画面を PC の仮想カメラにする」案が次の候補です（未実装）。

## 2. MediaPipe をどこで動かすか

| 場所 | 方法 | 状態 |
|---|---|---|
| PC のブラウザ | `web/index.html`。`@mediapipe/tasks-vision@0.10.35`（jsDelivr）+ モデルファイル（Google のストレージ、初回に取得） | ページは配信できた。**カメラでの追跡は未確認**（Pi に画面が無い） |
| PC / thor の Python | `pc/producer_py.py`。`mp.tasks.vision.HandLandmarker` の VIDEO モード、CPU 既定 | **MediaPipe 部分は未確認**。接続・再送・変換はテスト済み |
| スマホのブラウザ | 同じページを HTTPS で開く（`getUserMedia` は HTTPS か localhost が必要） | 未確認。Tailscale Serve が候補 |
| **Pi 4** | Python 版 MediaPipe | **動かない**（下記） |
| Pi の USB カメラを映像源にする | cameras-only の Web Remote（`:8765/api/stream/<name>`）を `producer_py.py --source <URL>` で読む | 未確認（実装はある） |

Pi 4 で動かなかった事情:

- mediapipe 0.10 系に aarch64 用の wheel が無い（`uv` の表示。Python 3.10 / 3.12 とも）
- mediapipe 1.4.0 は import できるが、起動時に `libEGL.so.1` が無くて落ちる
- opencv-contrib-python は `libGL.so.1` が無いと落ちる（Pi はヘッドレス）

これが「Pi では推論せず、関節点だけを受け取る」構成にした理由です。Pi 4 のメモリが 3.7GB・空き 0.9GB 程度で、過去に torch の演算で落ちた前例（so101-lab `F-20261018-03`）もあるため、Pi で推論する案は見送りました。

## 3. 既存の実装との比較

| 実装 | 内容 | 本ツールとの関係 |
|---|---|---|
| Seeed Wiki「AmazingHand Quick Start」内の **MediaPipe Hand Tracking Demo** | ブラウザの HandLandmarker（`@mediapipe/tasks-vision@latest`、GPU、1 手）が関節点を出し、ブラウザが指の角度（親指は IP、小指は除外）を求めて `ws://127.0.0.1:8765` に送る。Python 側が 20〜160° を開閉のオフセットに変換 | **土台**。指の角度式と 20〜160° の範囲はここから。ポートは Web Remote と衝突するため 8790 に変更。腕・安全策・縦横比の補正を追加。版は `@latest` でなく固定 |
| Seeed Wiki「SO-Arm with AmazingHand」 | リーダー腕 + AmazingHand のテレオペ | 本ツールの前提となる構成 |
| AmazingHand 公式 `Demo/HandTracking` | dora + 旧 API `mp.solutions.hands` + MuJoCo / mink の IK | 使わなかった。dora・MuJoCo・Rust が必要で重い。この作業環境では以前 dora のメッセージ形式の不一致で動かなかった（今回は再確認していない） |
| LeRobot `phone` テレオペレータ | ARKit / WebXR の手の姿勢を使う。カメラ映像は使わない | 今回は対象外。Quest 3 案（§5）では参照価値あり |

## 4. Project SuperDex（Meta）— 今ある実機のハンドを動かす用途には使えない

GitHub の README（`stable` ブランチ、2026-12-12 取得）による内容:

| 項目 | README の記載 |
|---|---|
| 位置づけ | 「統合シミュレーションプラットフォーム」。物理エンジン、ロボティクス SDK、レコーダー、オーサリング用スタジオ、RL ラボ（early preview、Gymnasium 形式の API） |
| Teleop | Unreal Engine 5 のプラグイン。「virtual/physical teleoperation とデータ収集」。Quest 3 上で単体で動く版は実験的で、README の文言は「scalable **virtual** teleop」 |
| 動作環境 | Python 部: Linux (x86_64) / Windows (x86_64) / macOS (ARM)、CPython 3.12 以上。Teleop: **Unreal Engine 5.5 on Windows (x86_64)**。Quest 単体版は UE 5.8 |
| ライセンス | 自前のコードは Apache-2.0。アセットと文書は CC-BY-4.0（GitHub API でも Apache-2.0 を確認） |
| 無いもの | README に `hand tracking` / `real robot` / `hardware` / `dataset` の語は無い。実機ロボットをつなぐ手順やインターフェースの記載も無い |

**評価**: 今ある実機の AmazingHand（Feetech サーボ、シリアル）を動かす道具としては使う道が README の範囲では示されていません。目的がシミュレータ内のデクスタラスハンドの研究・データ収集なら候補になりますが、Windows x86_64 と Unreal Engine が必要です。今回は使わない、という結論です。

### 2026-12-13 の追加調査（README の外も調べた）

README のほかに、公式ドキュメント、`stable` ブランチのプラグインと `teleop.proto`、CHANGELOG を読みました。**実行はしていません**。

| 項目 | 内容 | 根拠 |
|---|---|---|
| 版 | CHANGELOG の最新は 1.1.0 | CHANGELOG |
| Quest 3 単体 | README に「SuperDex Teleop can run natively on-device on Quest 3 (experimental). No remote PC, no streaming.」。CHANGELOG に「Standalone Meta Quest packaging with UE 5.8 is experimental.」 | README、CHANGELOG |
| 手の入力 | OpenXR の hand tracking のみ。公式: 「OpenXR hand tracking is currently the only open-source device integration.」「Additional pose sources are planned for future releases.」 | Teleoperation の文書 |
| Quest 版の SDK | 「It uses Epic's OpenXR integration and does not require the Meta XR Plugin.」 | Quest Packaging (Experimental) の文書 |
| リターゲット先 | 同梱の例は Wuji Hand 2、Tesollo DG-5F、Robotiq 2F-85 と、FR3 V2 / Tianji M6 との組み合わせ。SO-10x と AmazingHand は無い | CHANGELOG、Teleoperation の文書 |
| 外部へのインタフェース | `TeleopNodeZenoh`（任意、既定は無効）。Zenoh + protobuf (nanopb)。`superdex.teleop.v1` の `DoubleArray` と `PoseArray`。キーは `teleop/robot_name/arm_joint_targets` の形 | プラグインの README、`teleop.proto` |
| 実機についての注意 | 「A simulated example is not a ready-to-use real-robot safety or control stack.」「These checks are interaction safeguards, not a complete real-robot safety system.」 | Teleoperation の文書 |
| ROS | 自作はできるが「It is an extension interface, not a bundled ROS integration.」 | 同上 |
| 記録 | Rerun のエピソード形式。LeRobot 形式への書き出しは見つからない | CHANGELOG |
| ライセンス | README の License 節: 自前のソースは Apache 2.0、アセットと文書は CC-BY-4.0（個別の記載があるものを除く）、`superdex_mesh_cli` は GPLv3。「Certain third party dependencies and third party assets in this repo are licensed for non-commercial/academic uses only.」どれが該当するかは各ファイルの LICENSE / NOTICE で確認する必要があります（未確認） | README |

**評価（変更なし）**: v1.1.0 で外部プロセスへ関節目標を送る道 (`TeleopNodeZenoh`) はできましたが、出力は同梱ロボット向けのリターゲット結果です。SO-102 と AmazingHand を動かすには、Windows 上の Unreal Engine で両方の定義と IK 設定を自作し、Zenoh から Feetech のシリアルへの変換も書くことになります。実機の入力装置としては引き続き使わず、シミュレーションと合成データの候補として残します（§9）。

## 5. Quest 3 のハンドトラッキングに置き換える道（評価）

**分かっていること**

- ラボには既にコントローラー方式のブリッジがある: `so101-lab/bridges/isaacteleop_to_so101/`。Quest → CloudXR → メインPC の Isaac Teleop → `ws://<Pi>:8870/teleop` → SO-101。契約は `ee_pose` + `gripper`（`docs/09`）。**ハンドトラッキングのコードは無い**
- NVIDIA Isaac Teleop はハンドトラッキングに対応している（パッケージ `isaacteleop[cloudxr,retargeters-lite]`。`retargeters`（dex-retargeting）は x86_64 のみ）。ただし上流 LeRobot の例が実装しているのは XR コントローラー + リーダー腕のみ（`lerobot/docs/source/isaac_teleop.mdx`）
- 本ツールの Pi 側は「`lm` フレームを WebSocket で送るもの」なら何でも受け付ける（`docs/design.md` §5）

**置き換えの候補**

| 案 | 内容 | 必要な作業 | 未確認点 |
|---|---|---|---|
| A | Quest のブラウザで WebXR のハンドトラッキング（25 関節）を読み、21 点に変換して `:8790/ws` に送るページを作る | 変換と送信のページ。HTTPS が必要 | Quest Browser での hand-tracking の有効化方法、関節の対応 |
| B | メインPC の Isaac Teleop 側でハンドトラッキングを受け、既存ブリッジに指関節を追加する | ブリッジ契約の拡張（`docs/09` の変更） | Isaac Teleop の手の出力形式、今回のリポジトリ改名の影響 |

**進め方の評価**: まず MediaPipe 版を実機で一度動かして、安全策と指の向き・範囲を確かめる方が早いです。Pi 側（状態機械・安全策・`move_fingers`）はそのまま流用でき、送信側だけを差し替えられます。

**2026-12-13 の更新: 候補 A を実装しました**（`web/xr.html` · `web/xr.js` · `xr.py`）。ライセンス上の理由は §9 に書きました。

- ページは測った 25 関節と頭の姿勢を送るだけにして、21 点への変換とスイッチの判定は Pi 側の `xr.py` で行います。変換を Python のテストで押さえられるようにするためです（`docs/design.md` §5）。
- 関節の対応は確認できました。WebXR は手首、親指 4、各指 5（手根骨から指先）の順で、MediaPipe に手根骨の点がないため指先の番号が 1 つずつずれます。
- 独自の HTTPS は自己署名証明書で出します。Meta SDK も第三者 JS も使いません。
- Quest 3 実機での確認（セッションが開けるか、AR での手の追跡、グーの閾値）はまだです（`docs/verification.md` §3、so101-lab の `docs/28`）。
- 候補 B は見送りです。CloudXR は NVIDIA の別ライセンスが必要で、WebXR だけで足りるためです。

## 6. 注意（2026-12-12 時点）

- `https://github.com/NVIDIA/IsaacTeleop` は `NVIDIA/IsaacCapture` へリダイレクトされます（GitHub API で確認。説明は "Shared capture infrastructure for teleoperation and egocentric data"、Apache-2.0）。ラボの `docs/00` · `docs/07` · `docs/08` は旧名のままです。旧 URL は転送されるのでリンクは壊れていません。パッケージ名 `isaacteleop` や手順への影響は調べていません
- `pypi` の mediapipe 最新は 1.4.0 です。`pc/requirements.txt` は `>=0.10.21,<1.0` に固定しています。1.x はこの Pi では起動に `libEGL.so.1` が必要でした

## 7. 商用利用での確認（2026-12-12）

共有された報告書（Quest 3 + ハンドトラッキング → ACT → HIL-SERL の商用構成）を一次情報と照合した結果のうち、ライセンスと実装に関するもの。ID は so101-lab の `docs/reports/references.md`。

| 項目 | 確認できたこと | 商用での意味 |
|---|---|---|
| LeRobot（R-CODE-LEROBOT） | Apache-2.0。HIL-SERL のドキュメントは `main` にだけある（R-DOC-LEROBOT-HILSERL） | コードは使える。ACT からの重みのウォームスタートは無い |
| SO-102 の LeRobot 対応（R-CODE-SOARM102-LEROBOT-PLUGIN） | Robonine 製の α版プラグイン。`lerobot==0.6.1` に固定。Apache-2.0 | ラボのフォークと公式プラグインのどちらで行くか決める必要がある |
| SO-ARM102 の資産（R-DOC-SOARM102-SPEC · R-ASSET-SOARM102-MJCF） | CAD は CERN-OHL-P-2.0、URDF / MJCF は CC-BY-4.0、ソフトウェアは Apache-2.0 | 改変した CAD 部品を配布するなら同じライセンスで公開。シミュレーション資産は帰属表示 |
| Isaac Lab（R-CODE-ISAAC-LAB） | BSD-3-Clause。動かすには Isaac Sim の EULA | 報告書の「Apache-2.0」は誤り |
| GR00T N1.7（R-MODEL-GR00T） | コード Apache-2.0、重みは NVIDIA Open Model License。README に商用可の明記あり | N1 / N1.5 の重みは非商用。使う前にライセンス本文を確認 |
| MANO 系の手の推定（R-LIC-MANO · R-CODE-HAMER） | MANO のモデルは研究目的のみ。HaMeR のコードは MIT でも MANO が必須 | 商用にはそのまま使えない。AmazingHand 公式の MediaPipe 方式（Apache-2.0）は使える |
| Vuer · dex-retargeting（R-CODE-VUER · R-CODE-DEX-RETARGETING） | どちらも MIT。dex-retargeting に AmazingHand の設定は無い | Quest 3 のブラウザ (WebXR) 経由なら Meta SDK の同梱を避けられる見込み（要法務確認） |
| ホビーサーボ | 過負荷保護や停電でトルクが切れ、腕が落ちる | 製品には別の安全策が要る |

報告書の「RCSV の論文」は存在しない（業者ブログの試算）。ラボ全体の監査は contact-juggling の T-21（旧 so101-lab T-P2-16）。

## 8. 出典

| 出典 | 使った内容 | ライセンス |
|---|---|---|
| [MediaPipe Hand Landmarker（Google）](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) | 関節点の定義 | モデル・コード共に Apache-2.0 |
| [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | Python API | Apache-2.0 |
| [`@mediapipe/tasks-vision`](https://www.npmjs.com/package/@mediapipe/tasks-vision) 0.10.35 | ブラウザ側 | Apache-2.0 |
| [AmazingHand Quick Start（Seeed Wiki）](https://wiki.seeedstudio.com/hand_amazinghand) | ハンドの仕様。MediaPipe Hand Tracking Demo（指の角度式、20〜160°） | 記事のライセンス表記なし（**要確認**）。ハンド自体は Code: Apache-2.0 / Mechanical Design: CC BY 4.0 |
| [SO-Arm with AmazingHand（Seeed Wiki）](https://wiki.seeedstudio.com/soarm_amazinghand_teleop) | リーダー腕とのテレオペ | 記事のライセンス表記なし（**要確認**） |
| [pollen-robotics/AmazingHand](https://github.com/pollen-robotics/AmazingHand) | 公式デモ `Demo/HandTracking` | Apache-2.0 |
| [xiehuangbao888/lerobot（`soarm_amazinghand` ブランチ）](https://github.com/xiehuangbao888/lerobot/tree/soarm_amazinghand) | SO-102 + AmazingHand のロボットクラス | Apache-2.0（LeRobot 由来） |
| [Blackview 公式: BV100](https://store.blackview.hk/blogs/gadgets-news/what-can-bv100-ai-glasses-do) | 製品情報 | 製品情報（N/A） |
| [Blackview BV100 レビュー（androidtvbox.eu）](https://androidtvbox.eu/blackview-bv100-review-budget-ai-smart-glasses) | 録画・転送・バッテリーの記載 | 記事（N/A） |
| [facebookresearch/project_superdex](https://github.com/facebookresearch/project_superdex) | §4 | コード Apache-2.0 · アセットと文書 CC-BY-4.0 |
| [NVIDIA IsaacTeleop → IsaacCapture](https://github.com/NVIDIA/IsaacTeleop) | §5 · §6 | Apache-2.0 |
| ローカル `~/robot/lerobot/docs/source/isaac_teleop.mdx` · `third_party_robots.mdx` | 上流 LeRobot の Isaac Teleop 対応範囲 | — |
| ローカル `~/robot/so101-lab/docs/09_bridge_contract.md` · `bridges/isaacteleop_to_so101/README.md` | 既存ブリッジの契約 | so101-lab |
| [aiohttp](https://pypi.org/project/aiohttp/) 3.14.5 | Pi 側サーバ | Apache-2.0 AND MIT |
| [websockets](https://pypi.org/project/websockets/) | PC 側 | BSD-3-Clause |
| [pynput](https://pypi.org/project/pynput/) | PC 側のキー入力 | LGPL-3.0 |
| [opencv-python](https://pypi.org/project/opencv-python/) | PC 側 | Apache-2.0 |
| [WebXR Hands（Meta Horizon OS のブラウザ）](https://developers.meta.com/vr/documentation/web/webxr-hands/) | §9.3: 25 関節、palm pinch の予約 | 文書（N/A） |
| [Mixed Reality Support in Quest Browser（Meta）](https://developers.meta.com/vr/documentation/web/webxr-mixed-reality) | §9.3: `immersive-ar` のパススルー | 文書（N/A） |
| [WebXR Hand Input — Level 1（W3C）](https://www.w3.org/TR/webxr-hand-input-1/) | 関節名と並び | 仕様（N/A） |
| [mmpose（RTMPose）](https://github.com/open-mmlab/mmpose) · [projects/rtmpose の README](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) · [COCO 学習の設定](https://github.com/open-mmlab/mmpose/blob/main/configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py) | §9.2 | **Apache-2.0**（コード）。重みは学習データのライセンスに従う |
| [COCO-WholeBody](https://github.com/jin-s13/coco-wholebody) | §9.2 | **非商用**（"ONLY for research and non-commercial use"） |
| [rtmlib](https://github.com/Tau-J/rtmlib) | §9.2 | Apache-2.0（未導入） |
| [Open-TeleVision](https://github.com/OpenTeleVision/TeleVision) | §9.3 | Apache-2.0（未導入） |
| [NVIDIA Isaac Capture](https://github.com/NVIDIA/IsaacCapture) | §9.1 | Apache-2.0（既定）。CloudXR と OVXR 系は NVIDIA の別ライセンス |
| [Abdlkarim ら 2024（Behavior Research Methods 56(2)）](https://doi.org/10.3758/s13428-022-02051-8) | §9.3: Meta Quest 2 の手トラッキング精度 | 論文（N/A） |
| [SuperDex の Teleoperation](https://projectsuperdex.com/robotics/docs/latest/unreal/teleoperation/) · [Quest Packaging (Experimental)](https://projectsuperdex.com/robotics/docs/latest/unreal/tutorials/quest/) · [CHANGELOG](https://github.com/facebookresearch/project_superdex/blob/stable/CHANGELOG.md) | §4 の追加調査 | Apache-2.0 / CC-BY-4.0（README） |
| [Unreal Engine のライセンス](https://www.unrealengine.com/en-US/license) | §9.1: SuperDex に必要 | Epic の EULA（独自。要確認） |
| [phosphobot](https://github.com/phospho-app/phosphobot) · [vr-teleop-kit](https://github.com/oscardvs/vr-teleop-kit) · [lerobot_teleoperator_so101_vuer](https://github.com/Oasis-Uniandes/lerobot_teleoperator_so101_vuer) | §9.1 | MIT · Apache-2.0 · **表記なし** |

## 9. 入力方式の比較と商用利用（2026-12-13）

「動画・画像（カメラ）」と「Quest 3」のどちらで操作するかを、商用利用できる部品に限って調べました。ライセンスは一次資料（LICENSE ファイル、公式の README とドキュメント、設定ファイル）から読みました。「評価」はそれに基づく判断で、動かして確かめたものではありません。実機での確認は [verification.md](verification.md) です。

### 9.1 判定

| 方式 | ライセンス（確認） | 商用 | 適合（評価） | 判断 |
|---|---|---|---|---|
| Quest 3 のブラウザ + 自作の WebXR ページ | Web 標準の API のみ。Meta SDK も第三者 JS も不要 | ○ | 25 関節をメートル単位で取得。推論が要らず、Pi の :8790 にそのまま乗る | **採用**。§5 の候補 A（`web/xr.*` と `xr.py`） |
| カメラ + MediaPipe（現行） | コードは Apache-2.0。モデルファイル `hand_landmarker.task` 単体の明記は未確認 | ○ 見込み（要確認） | 21 点。単眼なので奥行きは推定。推論は PC のブラウザか Python | **維持**。実機確認は T-P2-07 · T-P2-08 |
| RTMPose（mmpose） | コードは Apache-2.0。公式の学習済み重みは非商用のデータセットで学習 | ×（公式の重み） | 体は 17 点で指の点は無い。指を出すモデルは非商用データで学習 | **使わない**（§9.2） |
| Open-TeleVision（+ Vuer） | Apache-2.0（Vuer は MIT） | ○ | Quest 3 はブラウザの WebXR 経由。指は dex-retargeting、腕は Pinocchio の IK で、PC 側に一式が要る | 参考実装。未導入 |
| NVIDIA Isaac Capture（旧 Isaac Teleop）+ CloudXR | 本体は Apache-2.0。CloudXR のネイティブライブラリと OVXR 系は NVIDIA の別ライセンス | 要確認（EULA） | ラボの Quest ブリッジ（so101-lab の docs/09）はコントローラー方式。手を橋渡しするコードは無い | 現状維持。今回は使わない |
| コミュニティ製（phosphobot · vr-teleop-kit · lerobot_teleoperator_so101_vuer） | MIT · Apache-2.0 · ライセンス表記なし | ○ · ○ · **不可**（表記が無いものは許諾が無いのと同じ） | いずれもコントローラーか、手首の姿勢とピンチのみ。指関節は出ない | 見送り |
| Meta Movement SDK | Oculus SDK ライセンス（独自） | 要確認 | Unity / Unreal が必要 | 不要。ブラウザ経由なら同梱しない |
| Project SuperDex | 自前のソースは Apache-2.0、アセットと文書は CC-BY-4.0。README に「一部の第三者依存・アセットは非商用/学術のみ」と明記。Unreal Engine は Epic の EULA | 条件付き | シミュレーション内のテレオペ。SO-10x と AmazingHand の定義は無い（§4） | 実機には**使わない**。シミュレーション用の候補 |
| OpenPose · MANO 系（HaMeR · WiLoR · FrankMocap · Hand4Whole）· Ultralytics YOLO | 非商用 · 非商用（MANO が必須）· AGPL-3.0 | × | — | 対象外 |

### 9.2 RTMPose について

**確認できたこと**

- コード（mmpose）は Apache-2.0 です。
- `projects/rtmpose/README.md` に license · commercial · academic の語は **1 件もありません**。重みの商用可否について、公式の説明も保証も無い状態です。
- 公式の学習済み重みの学習データは、README に次のように書かれています。

| 重み | 学習データ（README の記載） | 商用での意味 |
|---|---|---|
| 体（`projects/rtmpose` の主要モデル） | AI Challenger + COCO。`*` 付きは 7 データセット（AI Challenger, MS COCO, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18） | AI Challenger は配布元が非商用と明記（OpenDataLab の記載。原文は未確認） |
| 手（21 点） | 5 データセット（COCO-Wholebody-Hand, OneHand10K, FreiHand2d, RHD2d, Halpe） | COCO-WholeBody は非商用 |
| 全身 RTMW（133 点） | 14 データセット（AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18, COCO-Wholebody, UBody, Human-Art, WFLW, 300W, COFW, LaPa, InterHand） | COCO-WholeBody と Human-Art は非商用 |
| DWPose | COCO-WholeBody と UBody | 非商用 |

- COCO-WholeBody の README（Terms of Use）: 「COCO-WholeBody dataset is ONLY for research and non-commercial use.」。商用は同じページに記載の窓口への連絡が必要です。
- 本体ライブラリ側に COCO のみで学習した体モデルがあります（`configs/body_2d_keypoint/rtmpose/coco/`）。ただし設定ファイル `rtmpose-m_8xb256-420e_coco-256x192.py` では、バックボーンの初期値が `cspnext-m_udp-aic-coco_210e-256x192-…pth`（AIC+COCO の事前学習）です。
- 体モデルの出力は 17 点（Halpe26 は 26 点）で、手の点はありません。
- 性能の記載は「Our RTMPose-m achieves 75.8% AP on COCO with 90+ FPS on an Intel i7-11700 CPU and 430+ FPS on an NVIDIA GTX 1660 Ti GPU」です。

**評価**

- 公式の重みはそのままでは商用に使えません。
- 仮に体モデルだけを商用で使えたとしても、指の点がないので AmazingHand を動かせません。
- 商用で RTMPose 系を使う道は、商用可能なデータを集めて自前で学習し、ONNX に書き出すことです（`rtmlib` は Apache-2.0 で、mmcv が要りません）。今回は MediaPipe と Quest 3 を先に進めます。

### 9.3 Quest 3 の手トラッキング（確認できたこと）

| 項目 | 内容 | 根拠 |
|---|---|---|
| 関節 | ブラウザは手の追跡に対応。1 手 25 の skeleton joints | Meta の WebXR Hands の文書、W3C 仕様の関節一覧 |
| システム予約のジェスチャ | palm pinch は両手ともシステム用。**左手の palm pinch はメニューボタン扱いで WebXR セッションが終わる**。通常のピンチは手の Gamepad のボタンとして届く | Meta の WebXR Hands の文書 |
| 出ないもの | 肘・肩・体幹の関節（25 関節は手首と指のみ） | W3C 仕様の関節一覧 |
| パススルー | ブラウザは `immersive-ar` に対応。パススルーの画素は取得できない。対応機は Quest 2 と Quest Pro と記載（Quest 3 の明記は無し） | Meta の Mixed Reality Support in Quest Browser |
| 未確認 | `immersive-ar` のセッションで手の追跡が使えるか（文書に記載が無い）。自己署名証明書のページでセッションを開けるか | 実機で確認する（contact-juggling の T-24。旧 so101-lab T-P2-19） |
| 精度 | Meta Quest 2 の計測: 指先の位置誤差 平均 1.1 cm、指関節角の誤差 9.6°、遅延 45.0 ms | Abdlkarim ら 2024 |
| Open-TeleVision での Quest 3 | README は「For Meta Quest3, installation of the certificate is not trivial. We need to use a network streaming solution.」とし、ngrok で HTTPS を公開している | Open-TeleVision の README |

### 9.4 決定（評価）

1. **第 1 に Quest 3 + 自作の WebXR ページ**。推論が要らないので Pi に負荷が掛かりません。実距離の 3D 関節なので、指の角度が手の向きに依存しにくい。Meta SDK を同梱しないので、SDK のライセンスを確認する必要もありません。
2. **第 2 にカメラ + MediaPipe**（現行）。ヘッドセットを着けたくないときと、録画した映像の再生に使います。モデルファイルのライセンス表記は、配布の前に確認します。
3. **RTMPose と SuperDex は実機の入力には使わない**。SuperDex はシミュレーション用の候補として残します。

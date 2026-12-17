# MuJoCo Map Editor

点群から建物環境を再構成し、ロボットに依存しないMuJoCoシーン（MJCF）を生成するツールです。意味地図YAML・ボクセルNPZの作成も可能です。特定のロボット、実機ブリッジ、経路計画ノードは必要ありません。入力はPCD・PLY・XYZ・CSVです。

生成物の仕様と外部システムへの組み込み方法は、[18. 生成ファイルとデータ仕様](#18-生成ファイルとデータ仕様)・[19. 生成物の活用方法](#19-生成物の活用方法)を参照してください。

## 利用形態

- **MuJoCoシーン生成のみ**: ROS不要。PythonのGUIまたはCLIで、点群・任意の意味地図からMJCFを生成します。
- **意味地図・NPZも作成する**: ROS 2とQt/RVizで点群に注釈し、必要に応じて同じアプリ内のMuJoCo生成画面を開きます。
- **プレビュー**: 出力された環境だけをMuJoCoで表示・検証します。ロボットモデルは含めません。

### ROSを使わずにインストール・起動する

このディレクトリだけを別プロジェクトへコピーできます。Python仮想環境で実行してください。

```bash
python -m pip install ".[gui,mujoco]"
mujoco-map-editor
```

GUIなしで変換する場合は、追加依存なしの `python -m pip install .` でも利用できます。

```bash
mujoco-map-editor --pcd /path/to/map.pcd --headless --output /path/to/export
mujoco-map-preview --scene /path/to/export/scene.xml --check-only
```

2つ目のコマンド（MuJoCoでの読込検証）には `mujoco` 追加依存が必要です。階段・踊り場などの意味情報は `--yaml /path/to/semantic_map.yaml` で指定できます。新しい地図の階段は実際の段差と衝突する方式（`steps`）が既定です。既存のシーン設定を読み込んだ場合は保存済み設定を優先します。

## 統合版の操作の流れ

1. `ros2 launch mujoco_map_editor editor.launch.py` で起動します。
2. 点群を読み込み、床・階段・踊り場・侵入不可領域などを編集します。
3. 保存先を選び、**意味地図・NPZを保存**を押します。
4. シミュレーションも行う場合のみ、**保存後にMuJoCoマップ生成（オプション）** にチェックを入れて保存します。既定はOFFです。
5. 同じQtアプリケーション内でMuJoCoシーン調整画面が開きます。意味地図YAMLとその参照先のPCDを自動で引き継ぎます。PCDを変更することもできます。
6. 生成方式、格子寸法、階段モード、補修条件等を調整し、「設定を適用して再構築」→「MJCF / 設定YAMLを書き出す」を押します。

```text
<保存先>/
  semantic_map.yaml  # 床・階段・領域などの意味情報
  voxel_map.npz      # 床支持点・ボクセル・元点群
  preview.pcd
  mujoco/            # オプション画面で書き出した場合のみ
    scene.xml
    building.xml
    editor.yaml
```

MuJoCo側は意味地図YAML（床・階段・踊り場など）と元PCD（またはPLY・XYZ・CSV）から形状を生成します。NPZはMuJoCo生成には使用しません。YAMLの `source_map_path` から既存の点群を探し、見つからなければ `source_map` 等の相対参照を確認します。参照先が見つからない場合は、PCDを手動で指定してください。
シーン側で階段の寸法を修正しても、意味地図YAMLやNPZの元ボクセルには書き戻しません。オプションで生成した平滑床をNPZの床支持点に反映できます。
再生成時は最新の意味地図の注釈を優先し、以前のMuJoCo設定と階段ごとの生成モード等を復元します。
意味地図だけを保存し直した場合、既存のシーンは更新されないので必要に応じて再生成してください。
元PCDが移動・削除されても、NPZがあれば意味地図を再編集できます。ただしMuJoCoを生成するには対応するPCDが必要です。旧YAMLが `preview.pcd` を参照している場合はそのPCDが使われます。元PCDでの再生成が必要なら明示的に選択してください。

3Dプレビューを使う場合だけ `sudo apt install python3-matplotlib` 等で実行するPython環境にMatplotlibを用意してください。
MJCF生成にはMuJoCo本体は不要で、ネイティブビューアや物理シミュレーション時のみ必要です。

### NPZの床平滑化（MuJoCo共通処理）

「検証と保存」の **NPZの床支持面を平滑化（MuJoCoと共通処理）** は既定ONです。
MuJoCo本体やMatplotlibを起動せず、建物方式の平面フィット（ボクセル方式ならガウス平滑化）を共通の再構成コードで実行します。
元PCDが存在する場合はそれを用い、元PCDがなければNPZの保存点群を用います。

- **床平滑化強度**: 既定1.0、0〜10。0は平面化／ガウス平滑化を無効にする設定です。床支持面の再構成自体を止めるにはチェックを外してください。
- **床の未観測・補完領域も支持面に含める**: 既定OFF。ONはシミュレーション用の穴埋め・床補修を実機用の支持面にも含めるため、現地で確認した場合のみ使用してください。
- NPZの `floor_support_points`（XYZと高さ順のFloor番号）に平滑床を出力します。`points`、`raw_points`、`source_points` は保持するため、壁・階段の支持点や元点群は変更されません。観測済み床のXY支持範囲も保持します。
- MuJoCo調整画面で平滑化・抽出幅・格子などを変更したら再構築し、**生成した平滑床をNPZ床支持点に反映する** にチェックして書き出してください。NPZの床支持点だけを更新し、意味地図YAMLは変更しません。床ID・注釈高さが不一致の場合はNPZを更新しません。
- 外部アプリケーションで更新後の床支持点を使用するには、NPZを再読み込みしてください。壁・階段・侵入不可領域の判定は利用側で別途行います。
- CLIで同時更新する場合（明示的に `--update-npz` を指定）:

```bash
ros2 run mujoco_map_editor mujoco_editor \
  --project /absolute/path/to/output_map --headless --update-npz
```

### 保存済みプロジェクトからGUIなしでシーンを生成

```bash
ros2 run mujoco_map_editor mujoco_editor \
  --project /absolute/path/to/output_map --headless
```

元PCDへの参照が切れている場合、または別の点群を使用する場合:

```bash
ros2 run mujoco_map_editor mujoco_editor \
  --project /absolute/path/to/output_map \
  --pcd /absolute/path/to/source.pcd --headless
```

保存済みプロジェクトからMuJoCo調整画面だけを開く場合:

```bash
ros2 launch mujoco_map_editor mujoco_editor.launch.py \
  project:=/absolute/path/to/output_map
```

生成したシーンを確認:

```bash
ros2 launch mujoco_map_editor preview.launch.py \
  scene_path:=/absolute/path/to/output_map/mujoco/scene.xml
```

シミュレーション環境の意味情報が必要な場合は元の `semantic_map.yaml` と、生成された物理形状の情報を含む `mujoco/editor.yaml` を参照できます。
点群解析や実環境の地図利用だけなら、MuJoCoシーンの生成は不要です。

**詳細設定・既存MuJoCo操作機能:** [MUJOCO.md](MUJOCO.md)

---


`mujoco_map_editor`は、3D点群（PCD・PLY・XYZ・CSV）をボクセル地図へ変換し、複数階の経路計画に必要な意味情報をRVizで設定するROS 2パッケージです。

設定できる情報は次のとおりです。

- 各階の床面高さ（Floor）
- 上下階を接続する階段領域
- 階段間を接続する踊り場ポリゴン
- 通路の接続点を示す独立ポータル
- 任意の機体の横幅・長さ・安全余白
- Floorごとの侵入不可ポリゴン
- 点群から抽出した壁・柱からの床経路回避距離
- 階段両端の平坦部（床経路の階段侵入不可範囲を縮める距離）
- 点群の外れ値除去条件
- 斜めの地図に合わせるボクセル格子のYaw角
- 編集時に点群を見やすくするXYZ表示範囲

GUIで保存した`semantic_map.yaml`と`voxel_map.npz`は、対応する経路計画・ナビゲーションシステムに渡せます。

## 1. ビルド

ワークスペースのルートで実行します。

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select mujoco_map_editor --symlink-install
source install/setup.bash
```

このパッケージはROS 2 Jazzy、RViz2、PyQt5、NumPy、SciPy、PyYAMLを使用します。

## 2. 点群ファイルから開始する

```bash
source install/setup.bash
ros2 launch mujoco_map_editor editor.launch.py \
  map_path:=/path/to/map.pcd \
  output_directory:=/path/to/output_map
```

起動すると、操作用GUIとRVizが同時に開きます。指定したPCDが存在する場合は、自動的に読み込んでFloor候補を抽出します。GUI右下の **終了** ボタンを押すと確認ダイアログが表示され、終了を承認すると同じlaunchで起動したRVizも終了します。MuJoCoのオプションウィンドウでは **閉じる** ボタンで意味地図エディタに戻れます（生成処理中は完了まで閉じられません）。未保存の編集内容は自動保存されません。

| 形式 | 読み込み条件 |
|---|---|
| PCD | ASCII、バイナリ、PCLのバイナリ圧縮 |
| PLY | ASCII、リトルエンディアン／ビッグエンディアンのバイナリ。頂点のXYZを使用 |
| XYZ | 空白区切り。ヘッダーなしの場合は先頭3列をXYZとして使用 |
| CSV | カンマ区切り。`x,y,z` 列名があればその列を使用。ヘッダーなしの場合は先頭3列を使用 |

`map_path` にはどの形式も指定できます。入力座標の単位はmです。

`x`、`y`、`z`フィールドは必須です。`intensity`、`rgb`などの追加フィールドが含まれていても読み込めます。NaNまたはInfを含む点は読み込み時に除外します。

## 3. 保存済みの意味地図を開く

```bash
source install/setup.bash
ros2 launch mujoco_map_editor editor.launch.py \
  semantic_map_path:=/path/to/output_map/semantic_map.yaml \
  output_directory:=/path/to/output_map
```

GUIの**意味地図を開く**から選択することもできます。開いた地図の元点群と保存先がGUIに反映されます（起動時の明示的な `output_directory` を指定した場合はその保存先を優先）。別の点群を読み込むと、旧地図の床・階段などの注釈はリセットされます。同一の点群を再読込する場合は維持されます。

階段全体が点群の範囲外にある場合は、座標系または参照点群の不一致として階段ID・端点・点群範囲をログに表示し、意味地図保存およびMuJoCo生成を停止します。入力点群を確認し、元の地図と組み合わせてください。旧地図が自身の `preview.pcd` を元点群として参照している場合は、移動前の絶対パスではなく開いた地図のプレビューを優先し、同じディレクトリに保存するときは元点群を別ファイルに保全します。

`semantic_map.yaml`と`voxel_map.npz`は同じディレクトリに置いてください。保存済みの`voxel_map.npz`から表示を復元するため、元のPCDがなくても再編集できます。

MuJoCoエディタなどが出力した、`point_cloud`または`source_map`と`floors`を含む既存YAMLも**意味地図を開く**から読み込めます。YAMLが参照するPCDを表示し、既存の床・階段・踊り場を引き継いで追記できます。保存すると標準の`semantic_map.yaml`と`voxel_map.npz`に変換されます。元PCDの絶対パスも保存するため、MuJoCoマップエディタからこの`semantic_map.yaml`を直接読み込めます。

読み込んだ階段を確認してから追加する場合は、重複しないIDを指定し、4点（下側進入点、下端、上端、上側退出点）を順にクリックして**階段領域を4点で追加**します。検証後に保存すると、既存注釈を含む全階段が出力されます。

## 4. launch引数

| 引数 | 標準値 | 内容 |
|---|---:|---|
| `map_path` | 空（GUIで選択） | 新規編集するPCD |
| `semantic_map_path` | 空 | 再編集する`semantic_map.yaml` |
| `output_directory` | 空（新規時は `maps/semantic_map`） | 保存先ディレクトリ |
| `frame_id` | `map` | 保存する地図の座標系（RViz表示専用フレームとは独立） |
| `voxel_size` | `0.20` | ボクセル一辺の長さ[m] |
| `voxel_yaw_deg` | `0.0` | ボクセル格子のYaw角[度]。保存済み地図では保存値が優先 |
| `landing_aware_floors` | `false` | 起動直後の自動抽出で踊り場を中間floorとして検出する |

`semantic_map_path`に有効なファイルを指定した場合は、保存済み地図の設定が優先されます。

## 5. 座標系

新規地図の保存フレームの標準は`map`です。既存の意味地図では保存された`frame_id`（例: `odom`）を使用します。RVizでは専用の `mujoco_map_editor_view` フレームで点群・注釈・クリック入力を表示・処理するため、別の地図を開いてもFixed Frameを変更する必要はありません。表示座標は元のXYZと同一で、実機のmap/odom間のTFは生成しません。

別の座標系で作ったPCDを編集するときは、起動時に指定します。

```bash
ros2 launch mujoco_map_editor editor.launch.py \
  map_path:=/path/to/map.pcd \
  frame_id:=map
```

RVizに点群が表示されない場合は、RViz左上の**Global Options → Fixed Frame**が `mujoco_map_editor_view` になっているか確認してください。

## 6. GUIの基本操作

GUIは次の領域に分かれています。

1. **点群とボクセル**
2. **外れ値除去と表示範囲**
3. **Floor**
4. **意味情報**
5. **検証と保存**

ウィンドウ内にすべて表示されない場合は、GUIを上下にスクロールしてください。

## 7. 点群の読み込みとボクセル化

### 新しい点群を読み込む

1. **PCD選択**でファイルを選びます。
2. **ボクセル寸法 [m]**を設定します。
3. 地図の壁がX/Y軸に対して斜めなら、**ボクセル格子のYaw [°]**を壁の向きに合わせます。スライダまたは数値欄で-180～180度を設定できます。
4. **読込・ボクセル化**を押します。
5. 画面下部のログで、入力点数と生成されたボクセル数を確認します。

### ボクセル寸法の選び方

| 寸法 | 特徴 |
|---:|---|
| 0.10 m | 細かい形状を残せるが、点数と処理時間が増える |
| 0.20 m | 一般的な建物地図向けの初期値 |
| 0.30 m以上 | 軽量になるが、階段端や狭い通路の形状が粗くなる |

ボクセル寸法を変更した場合は、もう一度**読込・ボクセル化**を押してください。

Yawを変更すると、元の点群からボクセル格子を作り直してRVizへ反映します。格子だけを回転するため、PCD、RVizのFixed Frame、クリックした階段やポータル、保存後の経路目標の座標は回転しません。保存したYawは再編集時に復元されます。再編集で元のPCDが使えない場合も、保存済みの点群データから作り直せます。

## 8. 外れ値ボクセルを除去する

点群に平面から離れた孤立点や飛び出したノイズがある場合は、次の2つのスライダを使用します。

- **近傍半径**: 周囲を何ボクセル先まで調べるか
- **必要近傍数**: その範囲内に最低何個の別ボクセルが必要か

必要近傍数に満たないボクセルは外れ値として除去されます。判定にはXYZ方向の立方体近傍を使います。

最初は次の値を目安にしてください。

```text
近傍半径: 1 voxel
必要近傍数: 2～3
```

必要近傍数を`0`にすると外れ値除去が無効になります。GUIには削除数、清掃後の数、元のボクセル数が表示されます。

外れ値除去は保存データへ反映されます。値を大きくしすぎると、手すり、壁端、階段端などの細い構造も消えるため、RVizを見ながら少しずつ変更してください。元のボクセルは内部に保持されているため、値を戻せば再表示できます。

## 9. XYZ表示クリップ

階段や踊り場が上階の点群に隠れてクリックしにくい場合に使います。

各軸は独立して設定できます。

1. 使用する軸の`X`、`Y`または`Z`チェックボックスを有効にします。
2. スライダまたは数値欄で境界座標を設定します。
3. 標準状態では、指定座標以上のボクセルを隠します。
4. **反転（以下を隠す）**を有効にすると、指定座標以下を隠します。

複数軸を有効にした場合は、すべての条件が同時に適用されます。例えば、Zで上階を隠し、Xで建物の片側を隠せます。

表示クリップは`/semantic_editor/voxels`の表示だけに作用します。保存されるボクセル、Floor抽出、階段、踊り場は削除されません。境界値と反転状態は`semantic_map.yaml`へ保存され、再編集時に復元されます。

## 10. Floorを設定する

Floorは、経路計画で別々に扱う床面の高さです。3階建てなら通常3個作成します。

### 自動抽出

**床を自動抽出**を押すと、ボクセルのZ方向ヒストグラムから大きな水平面を検出します。折返し階段などで踊り場を経由する場合は、先に**踊り場あり: 中間床を1.5階・2.5階として抽出**を有効にしてから抽出してください。このモードでは各主階の間で小さくても連続した水平面を探し、階段の細い段面や壁の断面と区別して中間floorを1層追加します。通常階は`floor_1`、`floor_2`、`floor_3`、中間floorは`floor_1.5`、`floor_2.5`のように割り振ります。起動時から有効にする場合は`landing_aware_floors:=true`をlaunch引数に指定できます。

踊り場の高さが点群から検出できない場合は、手動でfloorを追加してください。抽出結果は候補なので、RVizの点群と高さを照合します。既存の意味地図で再抽出した場合は、近い高さのfloor IDと階段の接続参照を維持します。モード設定は`editor_settings.landing_aware_floors`として保存・復元されます。

抽出後は一覧の高さを確認してください。天井、踊り場、厚い床板の下面などが誤検出された場合は、項目を選択して**選択床を削除**します。

### 手動追加

自動抽出で不足する場合は、**床を手動追加**を押し、IDと高さを入力します。

推奨例:

```text
floor_1  z=0.0
floor_2  z=2.4
floor_3  z=4.8
```

踊り場ありの例:

```text
floor_1    z=0.0
floor_1.5  z=1.2
floor_2    z=2.4
```

踊り場を経由する2本の階段は、下側を`floor_1 → floor_1.5`、上側を`floor_1.5 → floor_2`へ接続します。踊り場ポリゴンも`floor_1.5`へ登録します。中間floorの登録だけでは階段や踊り場ポリゴンは作られません。

IDはFloor、階段、踊り場、ポータル、侵入不可領域を通して重複させないでください。

### 任意の機体のフットプリント

環境生成だけが目的の場合は、**機体寸法を使用 [m]**をOFFのままにしてください（新規地図の既定）。機体寸法による階段幅の検証や踊り場の追加クリアランスは適用されません。

ナビゲーション用の地図も作る場合はチェックを有効にし、機体外形に応じた以下の値を設定します。

- **幅**: 機体全体の最大横幅
- **長さ**: 機体全体の最大前後長
- **安全余白**: 機体外形の外側へ追加する余白

入力欄の初期例は幅0.50 m、長さ0.50 m、安全余白0.05 mです。これらは特定機種の寸法ではなく、使用する機体に合わせて変更してください。既存YAMLに `robot_footprint` があれば有効状態で復元されます。旧形式（`mujoco_default_stair_mode` が未記録のスキーマ1・旧シーンYAML）の省略された機体寸法・階段方式は、生成互換性のため従来の暗黙値を復元します。新規作成した地図ではこの挙動は適用されません。別の点群へ切り替えると機体寸法も未指定状態に戻ります。

階段内では `幅/2 + 安全余白` を両側の通過余裕として表示します。設定を無効にした地図には `robot_footprint` を出力しません。経路計画器側では必要な機体寸法・旋回半径を別途設定してください。

## 11. RVizで点を指定する

RViz上部のツールを切り替えて操作します。

- **Move Camera**: 視点の回転、移動、拡大縮小
- **Publish Point**: 点の指定

意味情報の入力ボタンを押してから**Publish Point**を選び、点群上を左クリックします。入力中の点と線は黄色で表示されます。

視点を動かしたいときは、いったん**Move Camera**へ戻します。視点を調整した後、再び**Publish Point**を選べば入力を続行できます。

クリックしにくい場合はGUI下部の`X / Y / Z`数値欄へ座標を入力し、**入力座標を追加**を押してください。クリック入力と数値入力は混在できます。

**Undo**は、入力途中なら最後の1点を取り消します。入力途中でなければ、現在の起動中に最後に追加した意味情報を取り消します。保存済み地図から読み込んだ項目は、意味情報一覧で選択して削除してください。

## 12. 階段領域を登録する

エディタでは走行経路そのものではなく、「この範囲が通行可能な階段である」という領域を登録します。1本の階段につき、低い側から高い側へ4つの基準点と階段幅を指定します。

```text
低い階の床本体
      ① lower_portal
             │ 平坦な進入区間
      ② lower_landing
             ╱
            ╱ 階段中心線
           ╱
      ③ upper_landing
             │ 平坦な退出区間
      ④ upper_portal
高い階の床本体
```

操作手順:

1. 他と重複しない階段IDを入力します。
2. **下側floor**と**上側floor**を選択します。
3. 実際にロボットが通れる階段幅を入力します。
4. 下りにも使用する場合は**双方向**を有効にします。
5. ②・③の基準点が実際の段より平坦側にある場合は、**階段下端の平坦部**と**階段上端の平坦部**を入力します。不要なら0 mです。
6. **階段領域を4点で追加**を押します。
7. ①下側ポータル、②下側踊り場、③上側踊り場、④上側ポータルの順に指定します。

②と③は階段領域のおおよその下端中央と上端中央です。この基準軸と階段幅から経路探索を行う領域が作られます。オレンジ色の四角形がRVizに表示される階段領域です。4点はいずれも階段の位置と向きを伝える注釈であり、必須通過点ではありません。

外部の経路計画器では、保存済み`voxel_map.npz`から階段領域内の支持面候補を抽出し、階段幅、機体寸法、段差、勾配、クリアランスなどを評価できます。水色の枠は設定した機体の横幅と安全余白に基づく通過範囲の目安です。

4点は形状の基準であり、安全な経由点そのものではありません。経路計画器を実装する場合は、段鼻を避けた進入・退出点や踊り場内の経路を別途生成し、衝突と通過能力を検証してください。

①と④は床本体側に置きます。②と③は、勾配が始まる直前と終わった直後に置きます。ポータルと踊り場を同じ位置にすると、階段へ向くための平坦な助走区間がなくなるため避けてください。

**壁・階段端の床経路回避範囲**で、地図全体の壁・柱からの回避距離を指定できます。これは点群の垂直な壁列を床経路の禁止セルに変換する際の余裕として利用でき、`static_wall_keepout_radius`として保存されます。0 mは追加余裕なしを表します。禁止セルの生成は利用側の処理です。既存の階段を調整するときは意味情報一覧で階段を選び、下端・上端の平坦部を変更して**選択階段に適用**を押します。値は`floor_keepout_lower_inset`と`floor_keepout_upper_inset`として保存されます。両端の合計は階段の水平長より短くしてください。桃色の枠が床経路から見た階段の侵入不可範囲、オレンジ色の枠が階段走行用の全領域です。これらの値は点群の精度、階段の形状、機体寸法に合わせて調整してください。実際の段面を床経路へ開放しないよう、点群と重ねて境界を確認してください。

## 13. 踊り場ポリゴンを登録する

踊り場は、連続する階段を安全に直接接続できる領域です。折返し階段では特に重要です。

1. 踊り場が属するFloorを**下側floor**欄で選択します。
2. 他と重複しないIDを入力します。
3. **踊り場ポリゴン開始**を押します。
4. 踊り場の外周を順番に3点以上指定します。
5. **ポリゴン確定**を押します。

頂点は時計回りまたは反時計回りに外周順で指定し、辺を交差させないでください。階段の到着側landing点と次の階段の出発側landing点が、どちらもポリゴン内に入るようにします。

外部の経路計画器では、同じ踊り場ポリゴンに接続する2本の階段を直接つなぐ候補を作れます。通過経路がポリゴン内に収まるか、機体外形や障害物に干渉しないかは利用側で判定します。

Floorの選択を間違えると、検証時にポリゴンの高さとFloor高さが離れているという警告が出ます。

## 14. 侵入不可領域を登録する

穴、手すりのない縁、柱の周囲、狭くて旋回できない場所など、点群だけでは安全性を判断できない
領域をFloorごとに登録できます。

1. 対象Floorを**下側floor**欄で選択します。
2. 他と重複しないIDを入力します。
3. **侵入不可ポリゴン開始**を押します。
4. 外周を順番に3点以上指定します。
5. **ポリゴン確定**を押します。

侵入不可領域はRVizに赤色で表示されます。外部の経路計画器では、ポリゴンを機体外形・安全余白に応じて膨張し、探索対象から除外するなどの方法で利用できます。階段領域も平面走行から除外し、指定した端部からの接続だけを許可するなど、移動方式に応じた制約を利用側で実装してください。注釈の登録自体は物理的な障害物の生成や進入制御を意味しません。

## 15. 独立ポータルを登録する

独立ポータルは、ドア、狭い通路、領域間の接続点などを1点で記録する意味情報です。

1. 所属するFloorを**下側floor**欄で選択します。
2. IDを入力します。
3. **ポータルを1点で追加**を押します。
4. 位置を1点指定します。

階段の4点に含まれる`lower_portal`と`upper_portal`は階段登録時に自動保存されます。通常、それらを独立ポータルとして重複登録する必要はありません。

## 16. 意味情報の削除と修正

登録済みの階段、踊り場、ポータル、侵入不可領域は**意味情報一覧**へ表示されます。

間違えた項目を修正する場合は、一覧から選択して**選択した意味情報を削除**し、正しい設定で登録し直します。Floorは上のFloor一覧から削除できます。

## 17. 検証

保存前に**検証**を押してください。結果はGUI下部のログへ表示されます。

主なエラー:

- IDが重複している
- Floorが1つもない
- 階段が存在しないFloorを参照している
- 階段の上下に同じFloorが指定されている
- 下側Floorの標高が上側Floor以上になっている
- 階段幅がロボットの横幅と左右の安全余白以下になっている
- 階段中心線が短すぎる、または上昇していない
- 踊り場、ポータル、侵入不可領域が存在しないFloorを参照している

主な警告:

- 踊り場のクリック高さと選択したFloor高さが離れている
- 最下階から到達できないFloorがある

エラーがある場合は保存できません。警告がある場合は保存できますが、意図した設定か確認してください。

## 18. 生成ファイルとデータ仕様

### 18.1 ファイル構成と用途

「意味地図・NPZを保存」で基本の3ファイルが生成されます。MuJoCo生成はオプションであり、シーンを書き出した場合のみ追加の3ファイルが生成されます。

```text
maps/site/
├── semantic_map.yaml   # 意味地図（注釈・座標系・設定）
├── voxel_map.npz       # 点群・ボクセル・床支持点
├── preview.pcd         # 清掃後の点群プレビュー
└── mujoco/             # オプション
    ├── scene.xml       # 単独で読み込める環境MJCF
    ├── building.xml    # 他のMJCFに組み込む環境形状
    └── editor.yaml      # シーン生成・再編集・支持面情報
```

| ファイル | 形式 | 主な活用方法 |
|---|---|---|
| `semantic_map.yaml` | YAML | 階層構造・階段接続・領域管理、地図表示、タスク計画 |
| `voxel_map.npz` | NumPy圧縮アーカイブ | 点群解析、床面抽出、障害物地図、経路計画用地図の作成 |
| `preview.pcd` | XYZバイナリPCD | 点群ビューア、地図の共有、形状確認 |
| `mujoco/scene.xml` | MJCF | MuJoCo環境プレビュー、物理・センサシミュレーション |
| `mujoco/building.xml` | MJCF include | 任意のロボット・機器を配置した既存シミュレーションへの環境追加 |
| `mujoco/editor.yaml` | YAML | シーン再生成、再構築結果の分析、衝突支持面の利用 |

MuJoCo専用GUI・CLIで単独生成した場合は、指定した出力ディレクトリの直下に `scene.xml`、`building.xml`、`editor.yaml` が出力されます。

**すべての座標は元点群と共通のXYZ座標［m］です。** 正のZ方向を上として床・階段を扱います。ボクセル格子のYawを変更しても、保存時に点群全体を別の座標系へ回転するわけではありません。別のCAD・SLAM・ロボットモデルと統合するときは、座標軸、単位、原点、姿勢を合わせてください。

### 18.2 semantic_map.yaml — 意味地図

点群だけでは識別しにくい、環境内の領域や階層間の接続関係を保存します。現在の新規保存形式は `schema_version: 1` です。

| キー | 内容 |
|---|---|
| `schema_version` | 意味地図の保存形式のバージョン |
| `frame_id` | 地図の座標系名（新規地図の既定は `map`） |
| `voxel_size` | ボクセル一辺の長さ［m］ |
| `source_map`, `source_map_path` | 元点群のファイル名・参照パス |
| `bounds` | XYZ各軸の最小値・最大値 |
| `floors` | 床ID、基準高さ `elevation`、高さ許容幅 `height_tolerance` |
| `stairs` | 階段領域、接続先の床、方向・幅など |
| `landings` | 踊り場のID、所属Floor、外周頂点 |
| `portals` | 出入口や接続点のID、所属Floor、XYZ位置、任意の階段・端部情報 |
| `keepout_zones` | 侵入不可領域のID、所属Floor、外周頂点 |
| `robot_footprint` | 任意の機体幅・長さ・安全余白［m］。無効時は新規地図には出力しない |
| `static_wall_keepout_radius` | 壁に対する追加回避距離の設定［m］ |
| `editor_settings` | 格子Yaw、床抽出モード、外れ値除去、表示クリップ等の再編集設定 |
| `mujoco_default_stair_mode` | MuJoCo生成時の既定の階段表現（新規地図では `steps`） |

主な階段データの例（意味地図から一部抜粋した架空の座標・寸法）:

```yaml
floors:
  - {id: floor_1, elevation: 0.0, height_tolerance: 0.25}
  - {id: floor_2, elevation: 2.4, height_tolerance: 0.25}
stairs:
  - id: stair_1
    annotation_type: stair_region
    lower_floor: floor_1
    upper_floor: floor_2
    lower_portal: [0.0, 0.0, 0.0]
    lower_landing: [1.0, 0.0, 0.0]
    upper_landing: [5.0, 0.0, 2.4]
    upper_portal: [6.0, 0.0, 2.4]
    centerline: [[1.0, 0.0, 0.0], [5.0, 0.0, 2.4]]
    region:
      lower_edge_center: [1.0, 0.0, 0.0]
      upper_edge_center: [5.0, 0.0, 2.4]
      width: 1.2
    width: 1.2
    bidirectional: true
    ascent_speed: 0.3
    descent_speed: 0.15
    floor_keepout_lower_inset: 0.0
    floor_keepout_upper_inset: 0.0
```

- `lower_floor` → `upper_floor` が上り方向で、`bidirectional: true` は下り方向も許可する注釈です。
- `centerline` と `region` は階段の中心軸と幅を表します。四隅の頂点が直接記録されているわけではありません。
- `ascent_speed` / `descent_speed` は移動速度の参考値［m/s］です。速度制御を実行する機能はありません。
- `floor_keepout_lower_inset` / `floor_keepout_upper_inset` は平面移動から階段を除外する領域を設定する際の端部の平坦距離です。
- `landings`・`keepout_zones` の各要素は `id`・`floor`・`vertices`（3点以上のXYZ頂点列）を持ちます。独立ポータルは `id`・`floor`・`position` を持ちます。

Floor IDは文字列です。IDの末尾を階番号として解釈せず、`elevation` または明示的な接続関係を使用してください。意味情報は環境の注釈であり、走行経路の確定、衝突判定、自己位置推定を自動的に行うものではありません。

### 18.3 voxel_map.npz — 点群・ボクセル・床支持点

NPZはNumPy配列をまとめたファイルです。専用のROSノードなしで `numpy.load(..., allow_pickle=False)` から読み込めます。

| 配列名 | 形状 | 内容 |
|---|---|---|
| `points` | (N, 3) | 外れ値除去後のボクセル中心のXYZ |
| `raw_points` | (R, 3) | 外れ値除去前のボクセル中心のXYZ |
| `source_points` | (S, 3) | ボクセル化前に読み込んだ元点群のXYZ |
| `voxel_size` | スカラー | ボクセル寸法［m］ |
| `frame_id` | スカラー文字列 | 地図座標系名 |
| `floor_support_points` | (F, 4) | 各床の支持点 `[x, y, z, floor_index]` |
| `floor_support_smoothed` | スカラー真偽値 | 床支持点に共通の床再構成処理を適用したか |
| `floor_support_allow_inferred` | スカラー真偽値 | 未観測・補完床を支持点に含める設定（平滑化時） |
| `floor_support_settings` | スカラー文字列 | 床再構成の設定をJSON文字列で格納（平滑化時） |

N・R・S・Fはそれぞれ別の点数です。古いNPZには一部の配列が存在しないことがあります。`floor_index` は0始まりで、意味地図の `floors` を `elevation` の昇順に並べた番号です。YAMLのリスト順やFloor IDの数字と混同しないようにしてください。

`points` は床・壁・天井・階段などを含む点群です。個々のボクセルに意味ラベルが割り当てられた3次元配列ではなく、XYZ座標の疎な点列です。占有確率、センサの自由空間観測、色や反射強度、時系列、センサ軌跡はこの形式には含まれません。

`floor_support_points` は床への支持面候補です。平滑化ONの場合はMuJoCoと共通の床再構成処理で得た床高さを用います。既定の未観測床補完OFFでは既存の観測済み支持範囲を維持します。平滑化OFFでは床の高さに近いボクセルを抽出します。平滑化は `points` や元点群には適用されません。床支持点が存在する場所でも壁や障害物との干渉、段差、床の穴などは別途評価が必要です。

### 18.4 preview.pcd — ボクセル点群

外れ値除去後のボクセル中心をXYZのみのバイナリPCDとして保存します。RVizの表示クリップは保存点群には適用されません。元の点群そのものではないため、細かな形状を再抽出する用途には元点群を使用してください。

CloudCompareやPCD対応の点群ライブラリで直接読み込めるため、地図編集結果の共有や清掃前後の比較にも利用できます。

### 18.5 scene.xml / building.xml — MuJoCo環境

点群と、指定した場合は意味地図から、床・壁・柱等の構造や階段を再構成したMJCFです。方式に応じてボックスやメッシュの形状を使用します。

- `scene.xml`: `<mujoco>` ルートを持つ独立したシーン。環境形状、必要なメッシュ資産、ライトを含みます。
- `building.xml`: `<mujocoinclude>` ルートを持つinclude用ファイル。環境のassetとworldbodyを含み、他のモデルに組み込めます。
- ロボット、アクチュエータ、センサ、制御器、初期姿勢などは含まれません。XML自体を読み込む際に元点群やNPZは不要です。

階段の生成モードでは、段差の見た目・物理衝突を区別できます。

| モード | 視覚・距離計測用の形状 | 物理衝突形状 |
|---|---|---|
| `steps` | 階段 | 階段 |
| `lidar_steps_ramp` | 階段 | スロープ |
| `lidar_only` | 階段 | なし |
| `ramp` | スロープ | スロープ |

`lidar_steps_ramp` は階段がgroup 0、衝突用ランプがgroup 4です。センサ・描画側で必要なgeom groupを選んでください。物理接触の有無は `contype`・`conaffinity` の設定等によります。段差の乗り越え能力や接触制御そのものを検証する場合は、実形状に対応するモードを選び、近似スロープで代用した結果と区別してください。詳細な再構成・衝突設定は [MUJOCO.md](MUJOCO.md) を参照してください。

### 18.6 editor.yaml — 再構成設定と実際の支持面

MuJoCo生成時の入力元、床・階段等の情報、調整した再構成パラメータを保存します。再生成時やシーン解析時に利用します。

| キー | 内容 |
|---|---|
| `editor_version` | シーン編集情報のバージョン |
| `point_cloud`, `source_map` | 生成に使用した点群への参照 |
| `mujoco_editor_settings` | セル寸法、平滑化、壁・床抽出、階段設定など |
| `floors`, `stairs` 等 | シーン生成時の地図情報（階段の推定・調整結果を含む場合がある） |
| `reconstruction_report` | 再構成時の接続・補修等の結果（生成方式に応じて記録） |
| `navigation_support` | 生成済み衝突形状から求めた支持面情報 |

`navigation_support` （version 1）の構造は次のとおりです。

- `surfaces`: 床・踊り場・接続部の支持面ポリゴン。各要素の `floor` がFloor ID、`vertices` が世界座標系のXYZ頂点列です。
- `stair_surfaces`: 階段の物理支持面ポリゴン。各要素の `stair` が階段ID、`vertices` がXYZ頂点列です。
- `stairs`: 衝突支持面を持つ階段の情報です。

この情報は実際に生成した衝突形状の上面から得られます。非衝突形状、壁、階段ガードは支持面には含まれません。`lidar_only` の階段には物理支持面がありません。スロープ方式ではスロープの支持面が記録されます。

元点群から取得した床支持点と、補完・近似を含むシミュレーションの支持面は同じとは限りません。どちらを利用するかは目的に応じて選択してください。

## 19. 生成物の活用方法

### 19.1 目的に応じたファイルの選択

| 利用目的 | 使用するファイル |
|---|---|
| 点群の計測・形状比較・可視化 | `preview.pcd` または `voxel_map.npz` |
| 多階層の地図管理・階段や出入口の接続管理 | `semantic_map.yaml` |
| 2D/2.5D/3D経路計画、地形判定 | `semantic_map.yaml` + `voxel_map.npz` |
| 地図ベースの自己位置推定に用いる参照点群 | 元点群またはNPZの点群（方式に応じて変換） |
| 任意の機器・ロボットの物理シミュレーション、センサ評価、学習環境 | `scene.xml` または `building.xml` + 任意のモデル |
| シミュレーションの接地位置・地形解析 | `editor.yaml` の `navigation_support` |
| 地図・環境の再編集と再生成 | 基本3ファイル + 元点群 + 必要に応じて `mujoco/editor.yaml` |

いずれも特定の移動方式やミドルウェアに依存しません。車輪型、脚型、固定設備、センサ等を扱う独自アプリケーションでも使用できます。参照点群を利用する自己位置推定では、位置合わせ、TF、位置推定器に必要な地図形式への変換は別途必要です。

### 19.2 Pythonで意味地図・点群を読み込む

以下はROSを必要としない例です。`maps/site` は実際に保存した地図のパスに変更してください。

```bash
python -m pip install numpy pyyaml
```

```python
from pathlib import Path
import numpy as np
import yaml

root = Path("maps/site")
meta = yaml.safe_load((root / "semantic_map.yaml").read_text())

with np.load(root / "voxel_map.npz", allow_pickle=False) as data:
    points = data["points"]
    voxel_size = float(data["voxel_size"])
    frame_id = str(data["frame_id"])
    support = data["floor_support_points"]

floors = sorted(meta["floors"], key=lambda f: float(f["elevation"]))
print("Frame:", frame_id, "Resolution:", voxel_size)
print("Points:", points.shape)
for i, floor in enumerate(floors):
    floor_points = support[support[:, 3] == i, :3]
    print(floor["id"], floor["elevation"], len(floor_points))

# 階層間の接続を表示（経路ではなく接続候補）
for stair in meta.get("stairs", []):
    print(stair["lower_floor"], "->", stair["upper_floor"])
    if stair.get("bidirectional", True):
        print(stair["upper_floor"], "->", stair["lower_floor"])
```

旧NPZに `floor_support_points` がない場合は、エディタで開いて再保存するか、床高さに近いボクセルを抽出して利用してください。Floorごとの支持点を使えば、XY方向に重なる複数階を分離して扱えます。

### 19.3 床支持点から2Dグリッドを作る

19.2のPythonコードに続けて実行する例です。最下階について、床支持点が存在するXYセルを抽出します。

```python
floor_index = 0  # 高さ順で選択（最下階）
resolution = voxel_size  # 出力グリッドの解像度 [m]

xy = support[support[:, 3] == floor_index, :2]
if len(xy) == 0:
    raise ValueError("Selected floor has no support points")

cells = np.unique(np.floor(xy / resolution).astype(np.int64), axis=0)
print("XY support cells:", cells.shape)
# セルの中心位置を世界座標に戻す
centers_xy = (cells + 0.5) * resolution
```

これは床支持セルの集合を作る例であり、完成した占有地図ではありません。移動用途に使う場合は、例えば次の処理を追加します。

1. 各階の床面と機体の高さに合わせて障害物候補を `points` から抽出する。
2. 侵入不可領域、壁・柱、階段の平面走行禁止範囲を必要に応じて反映する。
3. 機体の外形、旋回半径、段差・勾配の制限に合わせて移動可能セルを判定する。
4. 未観測セルを空き領域とみなさず、支持面の有無を検証する。
5. ROSの `nav_msgs/msg/OccupancyGrid`、画像、独自の地形グリッド等、利用する形式へ変換する。

床支持点のZを使えば高さ地図にも変換できます。階段を越える経路が必要な場合は、YAMLの階段接続や踊り場から階層間グラフを作り、各階の局所経路と組み合わせる方法があります。機体ごとの通行可能性は別途判定してください。

### 19.4 点群を汎用ビューアで確認する

例えばOpen3Dを使用すると、PCDとNPZのどちらからでも点群を表示できます。

```bash
python -m pip install open3d
```

```python
import open3d as o3d

cloud = o3d.io.read_point_cloud("maps/site/preview.pcd")
o3d.visualization.draw_geometries([cloud])
```

19.2で読み込んだ `points` や `floor_points` を表示したい場合は、`cloud = o3d.geometry.PointCloud()` として `cloud.points = o3d.utility.Vector3dVector(points)` のように設定できます。同じ方法で点群処理・集計・PLY等への変換を行えます。

### 19.5 MuJoCoで環境を単独で利用する

生成済みXMLを読み込むためにROSは不要です。エディタのプレビュー機能で形状とロード可否を確認できます。

```bash
mujoco-map-preview --scene maps/site/mujoco/scene.xml
mujoco-map-preview --scene maps/site/mujoco/scene.xml --check-only
```

MuJoCoのPython APIから直接利用する場合:

```bash
python -m pip install mujoco
```

```python
import mujoco

model = mujoco.MjModel.from_xml_path("maps/site/mujoco/scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("Environment geoms:", model.ngeom)
```

ここで読み込んだモデルは環境のみです。物理演算・センサ測定や学習に使用するには、目的に合う機器やロボットを追加してください。

### 19.6 既存のMJCFに環境を組み込む

`building.xml` を使えば、既存のモデルへ生成環境を追加できます。例えば以下の `simulation.xml` を `maps/site/` に保存します（`robot.xml` はユーザーが用意したモデル）。

```xml
<mujoco model="custom_simulation">
  <include file="mujoco/building.xml"/>
  <include file="robot.xml"/>
</mujoco>
```

既にロボットモデルを持つMJCFがある場合は、その `<mujoco>` 直下に `building.xml` のincludeを追加する方法でも構いません。環境側には `asset` と `worldbody` があるため、`worldbody` の内部にincludeしないでください。ファイルの相対パス、既存のcompiler設定、資産・形状名の重複、既存の床・壁の重複に注意してください。

ロボットの初期位置・姿勢は意味地図の床高さや生成した支持面を参照し、モデル原点から接地面までのオフセットも考慮してください。環境のXY/Z座標を確認し、初期状態で形状同士が貫通しないよう設定します。

組み込み後は19.5のロード方法やプレビューを用いて `simulation.xml` を確認します。任意のカメラ・距離センサ・制御器を追加でき、シミュレーション評価や学習環境の作成などに活用できます。

### 19.7 生成した衝突支持面をPythonで利用する

シミュレーションでの床高さ、接地点候補、生成した段面やスロープの幾何を参照する際は `editor.yaml` を使用できます。

```python
from pathlib import Path
import numpy as np
import yaml

info = yaml.safe_load(
    Path("maps/site/mujoco/editor.yaml").read_text()
)
support = info["navigation_support"]

for surface in support["surfaces"]:
    vertices = np.asarray(surface["vertices"], dtype=float)
    # ポリゴンの平均位置（配置候補の参考値）
    print(surface["floor"], vertices.mean(axis=0))

print("Stair polygons:", len(support["stair_surfaces"]))
```

ポリゴンから床面メッシュや高さ問い合わせ用データを作成することもできます。ただし、平均位置は機体の配置・通行が保証された点ではありません。ロボットの大きさや他の形状との衝突、傾斜、支持条件を追加で確認してください。

### 19.8 他のPC・ワークスペースへ地図を移す

- 意味地図を再編集するには、`semantic_map.yaml` と `voxel_map.npz` を同じディレクトリに置いてください。`preview.pcd` も一緒に保管すると形状確認に便利です。
- 元点群ファイルは通常自動コピーされません（旧形式の `preview.pcd` を元点群として使用している場合は上書き回避用のコピーが生成されます）。再構築する場合は元点群も保管し、参照が切れた場合はGUIまたは `--pcd` で明示してください。
- NPZには読み込んだ元点群のXYZが格納されるので、元点群を失っても意味地図の再編集・再ボクセル化が可能です。ただしMuJoCo再生成には点群ファイルが必要です。
- シミュレーションで使用するだけなら、生成済みの `scene.xml` または `building.xml` をコピーできます。再調整する場合は `editor.yaml` と元点群も保管してください。
- 地図とシーンを別々に更新すると、意味地図・床支持点・物理形状の間に差が生じます。更新後は必要に応じて再生成し、同じ版のファイル一式を配布してください。

点群から復元した環境は計測・ボクセル化・平面近似・穴埋め等の影響を受けます。実環境と同じ衝突形状や通行可能性を保証するものではありません。使用する用途で要求される精度に合わせ、元点群や現地情報との比較を行ってください。

## 20. ROSトピック

| 方向 | トピック | 型 | 内容 |
|---|---|---|---|
| Publish | `/semantic_editor/voxels` | `sensor_msgs/msg/PointCloud2` | 表示クリップ適用後のボクセル |
| Publish | `/semantic_editor/annotations` | `visualization_msgs/msg/MarkerArray` | 階段、安全通過範囲、踊り場、侵入不可領域、入力中の点 |
| Subscribe | `/clicked_point` | `geometry_msgs/msg/PointStamped` | RViz Publish Pointからの入力 |

点群とマーカーはTransient Localで配信されるため、RVizを後から起動しても最新データを受信できます。

## 21. 推奨作業手順

1. PCDを読み込み、ボクセル寸法と必要なら格子Yawを決める。
2. 外れ値除去を調整する。
3. Z表示クリップで各階を順番に見やすくする。
4. Floorを抽出し、高さと個数を確認する。
5. ナビゲーション用の地図の場合は機体寸法を有効にし、幅・長さ・安全余白を設定する。
6. 低い階から順に階段を登録する。
7. 折返し部など、階段間を移動する場所に踊り場ポリゴンを登録する。
8. 穴、縁、柱周辺などへ侵入不可ポリゴンを登録する。
9. 必要なら独立ポータルを登録する。
10. 検証し、エラーと警告を確認する。
11. 保存して、利用目的に応じて点群・注釈・シーンを検証する。

## 22. トラブルシューティング

### PCDを開けない

- 拡張子だけでなく、ファイル先頭のPCDヘッダーを確認してください。
- `FIELDS`に`x y z`が必要です。
- `SIZE`、`TYPE`、`COUNT`の要素数は`FIELDS`と一致させてください。
- 対応する`DATA`形式は`ascii`、`binary`、`binary_compressed`です。
- GUI下部に表示された具体的な`ERROR`を確認してください。

### 点群がRVizに出ない

- **読込・ボクセル化**後のボクセル数が0でないか確認します。
- RVizのFixed Frameを `mujoco_map_editor_view` に設定します。保存する地図の `frame_id` は変更しません。
- XYZ表示クリップを一度すべて無効にします。
- 必要近傍数を0にして外れ値除去を一度無効にします。

### 必要な壁や階段まで消える

必要近傍数を下げるか、近傍半径を上げます。細い構造を残したい場合は、必要近傍数を2程度から調整してください。

### Publish Pointでクリックできない

1. GUIで階段、踊り場、侵入不可領域、ポータルのいずれかの入力を開始します。
2. RViz上部で**Publish Point**を選びます。
3. 点群上を左クリックします。

視点移動中は**Move Camera**が選ばれているため、点は入力されません。操作が難しい場合は、GUIのXYZ数値入力を使ってください。

### クリックした点のZが不安定

上階や壁面が重なっている可能性があります。Z表示クリップで対象階以外を隠し、RVizの視点を斜め上から調整してください。必要なら数値入力でFloor高さに合わせます。

### 階段間の接続情報を確認したい

- 1→2階段の`upper_landing`と2→3階段の`lower_landing`が、同じ2階踊り場ポリゴン内にあるか確認します。
- 2点を結ぶ直線全体がポリゴン内に収まるよう、踊り場外周を指定します。
- 踊り場に`floor_2`が選ばれているか確認します。
- 利用する経路計画器で、踊り場・ポータルの接続条件と実際の通過経路を確認してください。

### 保存済み意味地図を開けない

`semantic_map.yaml`と`voxel_map.npz`が同じディレクトリにあることを確認してください。`schema_version`が未対応の場合も読み込めません。

## 23. RViz表示色

- ボクセル: 高さに応じたAxisColor
- 階段: オレンジ
- ロボット中心の安全通過範囲: 水色
- 踊り場: 緑
- 侵入不可領域: 赤
- 独立ポータル: 紫
- 入力途中の点と線: 黄

入力途中の黄色い表示を確認してから確定すると、クリック順の間違いを見つけやすくなります。

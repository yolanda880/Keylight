# NoteFall 白键深度实验

本项目使用 Astra Pro 测量实体白键的下沉和回弹，并将可见指尖对应到键面。全宽模式用于逐个音的训练和验证，五键模式用于详细研究多指搭放和深度曲线。位移单位为沿相机光轴的毫米。绝对音名由实琴音高确认；失去对应关系时使用相对键号。

## A49 自动标定与投影

新增左上角中文一键标定、49 键视觉几何、虚拟映射及第二显示器结构光投影标定。详见 [A49 使用与验证说明](CALIBRATION.md)。原有白键触键、音区和演奏功能保留。

## 在电脑上玩 NoteFall

桌面有两个可直接双击的快捷方式：

1. **NoteFall - 调整键盘位置** 打开 Astra Pro 全幅画面，左边是彩色，右边是深度。移动相机或钢琴时，让要弹的白键前端和两侧边界都留在画面里。
2. **NoteFall - 打开演奏页面** 启动相机和原版节奏游戏，默认选好 **Mary Had a Little Lamb**。相机测量期间把双手移开片刻。看到 **Astra Pro · Ready** 和 **Press any white key to start** 后，轻按任意可识别白键，等三拍倒数，再跟着屏幕上的音符弹。启动的那一下单独处理。再次双击入口会调出已有游戏窗口。

前端已开启时也可双击第一个入口调位，再双击第二个返回。两种模式共用一台相机；调位期间会暂停发送触键。项目内的对应入口是 `start_position.cmd` 和 `start_game.cmd`。项目移动后可用 `install_shortcuts.ps1` 在新路径重新生成桌面快捷方式。

硬件入口显示这台 A49 的全宽 49 键。当前演奏音区依据弹奏者在实体琴上的音名核对，旧映射中的 C4 对应实琴 C5。演奏配置在输入端升一个八度，屏幕音域为 C3–C7，中央白键为 C5。相机读到的按下和松开、落点对比、即时发声和新录音共用这一音高。歌曲使用自身的标准音高。页面的 **Last key** 可用来核对刚弹的键。用于深度训练的历史记录保留采集当时的音区。

在页面右侧展开 **Camera** 可调整距离、水平与垂直角度，以及 **Pivot X / Y / Z** 三个取景中心坐标。拖动滑杆即可看到变化，浏览器会记住基础视角。要恢复能看全 49 个琴键的默认视角，点播放栏上的 **Reset camera view**。这些控件调整屏幕中的三维画面，实体键区由 Astra Pro 的实测数据定位。

连接 Astra Pro，将键盘和相机放在已确认音名的固定位置。双击 `start_game.cmd`。首次安装需要 Python 3.12 x64 和带 npm 的 Node.js（本机已完成安装）。启动器准备独立依赖、交接空闲预览、打开原版 React / Three.js 游戏和小型相机窗口。启动时将双手移开片刻，等游戏显示 **Astra Pro · Ready**。若游戏已运行，再次启动会尝试把游戏窗口调到前台。

随意弹奏或录音时，在模式菜单选择 **Free play**。页面提示 **Enable sound** 时点击即可听到实时演奏。相机测得的按下、松开事件驱动原版音源和键位高亮。点 **Record**，若启用了节拍器就等四拍倒数结束，再弹琴。点 **Stop recording** 后这段演奏会进入录音库和时间线，点播放按钮可立即回放。在 **Show recordings** 的对应行可导出 `.mid`。在 **File** 里可打开原有的 `.mid` 或 `.nfz`、保存项目，或在 **Export** 中导出音频。录音库存储在使用本启动器打开的浏览器配置中。已有文件可从其他版本导入。当前相机输入使用固定力度并记录音高和时值。

把顶部 **Free play** 切到 **Rhythm game**，在 **Song** 中选择 **Mary Had a Little Lamb**，点 **▶ Play**，三拍倒数后跟着屏幕上的音符弹奏。七个白键目标依次是 **E4、D4、C4、D4、E4、E4、E4**。每个目标间隔一秒，连续弹 E4 时需要逐次松开。成绩页可选择 **Play again** 或 **Choose song**。关闭小型相机窗口会结束本次相机和游戏服务。

音符动画首次铺满目标琴键时按下该键。游戏取相机确认按下与铺满时刻之间的绝对时间差，早弹和晚弹使用同一标准。相差 **100 ms 以内（含）** 为 **Perfect**，超过 100 ms 且在 **250 ms 以内（含）** 为 **Great**。超过 250 ms 或按错音为 **Miss**。目标超过铺满时刻 250 ms 仍未命中时，记一次漏弹。

游戏使用相机测得的键面位移和邻键、指尖信息，经本机 WebSocket 将带时间戳的按下和松开发给原版评分器。曲谱提供目标音高。机位已确认时，正常游戏无需连接键盘 MIDI。电脑画面可独立演示。每局成绩保存至 `outputs/local/game/result-<id>.json`，本次会话的相机事件和浏览器确认保存在 `outputs/local/game/runs/<id>/events.jsonl`。

开发验证可运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -q`。在 `frontend` 下运行 `npm ci`、`npm test`、`npm run build` 验证及更新前端。在项目根目录运行 `.\.venv\Scripts\python.exe tests/game_browser_smoke.py`，以独立浏览器和脚本事件验证三档评分与保存。该测试可与现场演奏同时运行。

自由弹奏与录制的浏览器测试为 `.\.venv\Scripts\python.exe tests/studio_browser_smoke.py`，覆盖相机事件、原版录音库、同键连按、双音、工程保存与重开、回放、MIDI 及 WAV 导出。启动器会在首次安装时联网取得原版钢琴音色，保存在 `frontend/public/samples`，供本机回放及离线渲染使用。手动构建前可先运行 `.\.venv\Scripts\python.exe frontend/scripts/fetch-studio-piano.py`。

## 当前机位的可见白键模式

双击 `start_visible_keys.cmd` 打开全宽预览。上方为带琴键轮廓及指尖的彩色画面，下方为深度。启动或重新摆放后短暂移开双手，让相机重新测量静止键面。默认五键实验的入口见下节。

当前实机已将一个可见 C 键通过自身下沉以及 USB-MIDI 的配对信号确认为 C4；程序据此结合白键缝逐键定名。当前可测范围为 **D2 至 C6，共 28 个白键**。C6 的部分键面也有足够深度。C2 位于画面右边缘，彩色图能看到部分琴键，深度采样只覆盖到键缝附近。该键在本机位记为不可测。检测时使用逐键实测的静止深度和多个可用的键面区域。

正常预览无需 MIDI。实验录制接入同一键盘的 USB-MIDI 以获得每个真实声音对应的键号和事件时间。角色为训练、验证、独立测试，对应窗口 T、V、X，也可从命令行使用 `start_visible_keys.cmd --take train`，或以 `--study` 连续采集三段。每次依黄色轮廓弹奏，每个目标完成真实按下并松开后，提示移到下一键。其他真实音符、误触和相机漏报皆保留在档案里。原始录像和 MIDI 保存在 `sessions/<录制编号>/`。更换机位后如需重新确定八度，按 A，在高亮键上完成一次实际按下和松开。

宽键盘的实时检测配置在 `configs/visible_live.json`。默认的 `context_rule` 使用多个键面深度区域，并在相邻键短暂响应时结合可见指尖位置做确认。本轮实际训练了键面随机森林 `models/visible_study_v1/B_surface.json` 和使用相邻键深度的随机森林 `models/visible_neighbor_v1/neighbor_surface.json`。额外的独立挑战包含 28 键完整扫过以及相邻单音和双音。记录相机实时表现的有[第一次独立测试](outputs/visible_test_by_key.png)和[最后一次挑战](outputs/visible_challenge_by_key.png)。比较三个冻结版本的确认帧结果见[挑战对照报告](outputs/visible_challenge_comparison.json)。复现实验时选择一个新的输出目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
$run = "outputs/local/reproduce-visible"
& $py -m mlpiano.wide_training fit --train sessions/20261125-152622-221403 sessions/20261125-155529-675267 sessions/20261125-171425-084032 --output $run
& $py -m mlpiano.wide_training validation --experiment $run --session sessions/20261125-171522-809464
& $py -m mlpiano.wide_training test --experiment $run --session sessions/20261125-171708-158257
& $py -m mlpiano.live_metrics sessions/20261125-171708-158257 --output outputs/local/reproduce-visible-live.json
& $py -m mlpiano.hand_context_report sessions/20261125-171708-158257 --output outputs/local/reproduce-visible-hands.json
```

## 实时预览和调框

在 Windows 11 上连接 Astra Pro。键盘白键前端在图像上方，黑键朝下，保持目前的放置方向。启动时将手移开约两秒，直至显示逐键轮廓。初次安装使用 Python 3.12 x64。

```powershell
.\setup.cmd
.\start_camera.cmd
```

在窗口点 **Edit white keys**，或按 **E**。选择一个白键，然后拖绿色上边缘手柄或橙色下边缘手柄。选择 **All five keys** 可一起调整五个键，也可用 **Up 1 px** 或 **Down 1 px** 微调。**Save and test** 会将实际生效的边缘保存到 `configs/user_white_keys.json`，同步更新指尖匹配区与深度采样区，并回到实时画面。**Cancel changes** 放弃本轮修改。预览不持续录制演奏。按 **Q** 或关闭窗口退出。

每次启动预览时，程序用新的空琴 RGB-D 帧定位琴键，重测深度基准，检查是否还能辨认保存过的那组琴键，再恢复逐键修正。可以使用相机而不接 MIDI。更换整组琴键或机位后，先在预览中核对自动轮廓。黑键只提供图像中的定位参照，新实验的可编辑区域、深度输入和候选事件仅包含五个白键。

## 在当前窗口试弹

手指可以一起搭着 C4 到 G4，任选其一按下，或同时按两个白键。程序从各键可见表面的深度变化产生按下与松开事件，窗口显示音名并用绿色标出按住的键。若两帧都能把同一根手指唯一映射到该键，会额外显示手指候选；键面可见证据不足时会显示遮挡状态。这个预览可以一直开着，日常演奏只需相机。已保存的白键上下边缘会在下次定位成功时恢复。

需要获取独立评测标签时，接入琴的 USB-MIDI，在现有窗口点击 **Record study**。依次按屏幕提示完成三段演奏，每段约 64 秒，各自重测空琴并确认高亮 C4；完成后自动返回预览。关闭预览时也可从 `start_camera.cmd --study` 直接启动这个流程。每段的 `live_events.jsonl` 包含按键、视野中可辨的手指候选、证据帧时间、确认帧时间和 Python 实际发出事件的时间。

## 五指实验和独立参考

将电子琴的 USB 数据线接入电脑，作为实验标签源。在相机预览关闭后启动下述命令，或双击 `start_experiment.cmd`。只有一个 WinMM 输入时会自动选择，界面提示按住高亮的白键再松开。接到匹配的实际 C 音并在相应位置观测到手指或键面位移后才使用绝对音名。当前课堂琴的验证结果为 C4–G4。

```powershell
.\start_experiment.cmd --armed --plan configs/dark_pilot.json --environment lights_off
```

短测试为 45 秒。完整白键实验用默认计划，约五分钟，包含五指搭放、轮流按键、轻触、长按、双音和重复按键。在无 MIDI 的预实验中，可用 `--hand-start` 让搭手动作开始无标签采集；界面也支持按 U 明确选择无标签录制。动作提示仅是实验任务。与 MIDI 对照时，MIDI 仅作独立标签，任何时间和按键判定都不能使用未来帧或将提示当作答案。需独立录像标注指法才能评估“哪根手指”。

录制保存在 `sessions/<session_id>/`。其中有 `manifest.json`、`frames.sqlite3` 和 `summary.json`。档案保留未经应用层滤波的完整 640×480 注册深度（uint16 毫米，零为无效）、完整解码后的彩色图、设备深度时间戳、主机配对时间、MIDI 回调、校准参数、每帧关键点、掩码和特征。彩色输入走独立的 DirectShow 接口，两路没有公用曝光时钟。SDK 在设备内做注册，当前接口没有提供独立测得的原始深度内参和深度到 RGB 外参。45 秒录制约需 0.45 GB，实测大小取决于画面。

## 回放和评估

在 PowerShell 中可以用下面的命令选择最近一次录制。生成测量报告、重跑手部和深度特征、评估冻结规则是三个独立入口。摄像头可同时留在实时预览。

```powershell
$take = (Get-ChildItem .\sessions -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe -m mlpiano.archive $take
.\.venv\Scripts\python.exe -m mlpiano.report $take --output outputs/local/report
.\.venv\Scripts\python.exe -m mlpiano.reprocess $take --output outputs/local/new-features.jsonl
.\.venv\Scripts\python.exe -m mlpiano.rules $take --output outputs/local/rule-score.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

回放默认使用该次录制保存的逐键轮廓。新位置或新算法的几何实验可单独添加 `--recalibrate`。报告列出每个琴键、指尖和 ROI 的可靠覆盖、缺失量及曲线。仅凭一次录制无法独立验证规则或训练模型的泛化效果。硬件结果和待验证工作见 [PROGRESS.md](PROGRESS.md)，复用代码见 [SOURCES.md](SOURCES.md)。

## 模型比较和时序复核

验证和测试各使用整段独立录制。训练入口一次训练四个随机森林，依次使用指尖、键面、两者合并、合并加可靠性特征。程序在验证段比较这四个候选与两个规则检测器，按按下和松开的平均 F1、额外事件数量及固定候选顺序选定一个。测试入口只评估已选的冻结版本。当前实机预览采用 `configs/live_detection.json` 的 `fast_rule`；可选模式 `forest` 读取同文件指定的已训练 JSON 模型。

下面的命令可从已有三段录制复现实验，使用新的输出目录。实时延迟评估使用当时写入的事件时间。详情见[实机结果图](outputs/study_results.png)和[实际发出事件的评估](outputs/live_study_test.json)。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m mlpiano.forest train --train sessions/20261125-152622-221403 sessions/20261125-155529-675267 --validation sessions/20261125-155641-504684 --output outputs/local/reproduce-study
& $py -m mlpiano.forest test --experiment outputs/local/reproduce-study --test sessions/20261125-155752-424985
& $py -m mlpiano.live_metrics sessions/20261125-155752-424985 --output outputs/local/reproduce-timing.json
& $py -m mlpiano.study_figure outputs/local/reproduce-study/experiment.json outputs/local/reproduce-timing.json outputs/local/reproduce-study.png
```

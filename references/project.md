# 用自己的视频试剪

命令从包含 `beatmix.py` 的目录运行。依赖安装见[快速开始](../README.md)。如只用剪辑思路，可以直接阅读[舞台混剪方法](../SKILL.md)。

## 做出第一支短片

选两场同一首歌的相同动作，例如两次抬手都正好经过额前。把原片与音乐放进 `media` 文件夹。

```bash
python beatmix.py beats media/song.mp3 --start 0 --seconds 20
python beatmix.py init media/a.mp4 media/b.mp4 --music media/song.mp3 --bpm 120 --beats 4 --in-points 0.2 0.4 --first-beat 0 --music-start 0 --size 720x1280 --out edit.json
python beatmix.py check edit.json
python beatmix.py render edit.json --out take-01
```

示例每场四拍，120 BPM 下两秒切一次。`--in-points` 按输入顺序填写每个镜头的第一张可见画面在原视频里的秒数。示例从 A 的 0.2 秒开始，母版第 2 秒切入 B 的 0.4 秒。多于两个视频时可以按顺序继续加文件，入点数量要与文件数量相同。省略入点时，各段从头开始，轮廓模式会给第二段起的预换装留出少量素材。

`beats` 提供固定速度的候选值，输入至少四秒，分析区间可设 4 至 90 秒。`concentration` 越大表示该周期内的起音越集中，不代表准确率。副拍、半速与倍速可能混淆。`--music-start` 指从原音轨哪一秒开始用，`--first-beat` 是从截取后开头到第一拍的秒数。试听确认真正的强拍，音乐有变速时按乐句修订。主视频原声会被给定的配乐替代。

想用现成输入复现，先在根目录跑 `python beatmix.py demo --out demo-output`，随后执行以下命令。`examples/edit.json` 引用刚生成的 `demo-output/inputs`。示例本身用到的文件都可本地生成。

```bash
python beatmix.py check examples/edit.json
python beatmix.py render examples/edit.json --out take-02 --cache cache
```

## 改动一处，再看一次

用文本编辑器打开 JSON，保存为 UTF-8。项目内文件路径相对于 JSON 所在位置解析。移动项目时一并保留相对目录。Windows 路径可用正斜线。只使用自己信任的本地文件和工程。

| 字段 | 单位与用途 |
| --- | --- |
| `size`、`fps`、`share_fps`、`frames` | 输出宽高、母版与分享版帧率、母版总帧数。宽高取正偶数。 |
| `audio`、`music_start` | 本地音轨路径和截入秒数。若使用保调速度映射，另填[音乐锚点](runbook.md#剪辑表) `music`。 |
| `clips[].file`、`source` | 原片路径和轨迹日志里的机位标识。 |
| `clips[].first`、`fps`、`source_frames` | 原生起始帧号、帧率、帧数。只改 `first` 可挪入点，向后两张原生帧就加 2。 |
| `clips[].at`、`gesture` | 母版切入帧和动作备注。调整 `at` 后也要核验前后镜头、`cues` 和 `punches`。 |
| `clips[].focus`、`zoom` | 原片上的归一化取景中心和裁切倍率。中心默认 `[0.5,0.5]`，倍率从 1 开始，越大越近。 |
| `clips[].safe` | 可选干净区 `[左,上,右,下]`，均为原画幅比例。只使用框内画面，例如 `[0.06,0.04,0.93,0.96]`。素材本身太近时应先换机位。 |
| `clips[].track` | 可选眼位 CSV 路径。运动镜头由眼位驱动，`target` 为输出上的目标位置，取代固定 `focus`。 |
| `cues`、`punches` | 母版帧号配动作描述或补鼓强度。`init --punch` 会为剪点和最后一拍生成初值。 |
| `ending`、`audio_fade`、`ring` | `last_hit` 和 `fade_start` 是母版帧号。原配乐默认在结尾约 0.35 秒内收淡。设 `ring: true` 会改用短尾音设计，详见[配乐指南](rhythm.md)。 |

如 B 抬手比 A 晚一格，先在 B 的 `first` 加一，回看两侧连续几帧。若抬腕在画面里停了一下，检查是否把相同姿势展示了两次。用 `python scripts/mixclock.py edit.json --changed 1` 查看这次修改会涉及的母版范围。`--cache` 按画面内容复用已编码的片段，仍会重新读取素材和计算画面。检查并出片时不要修改输入。

跟拍 CSV 的表头为 `frame,x,y,h`。填本机位从 0 起算的原生帧号和原画面中的双眼中点横纵比例、脸框高度比例，覆盖 `check` 返回的 `native_ranges`，含首尾和借帧。短缺口可插值。做跨镜头排序时则将两个机位的坐标都投到相同输出画布，再按照[动作对位](picture.md)比较。程序不会自动辨认人物。

## 两种人物换装输入

选 `--mode cut` 可检查动作，`--mode light` 做轻量光效，`--mode body` 才按轮廓展开。轮廓模式需要下面任一输入。已有 `light` 剪辑表若改为 `body`，给 `first` 留够 `pre` 所需的源帧，或重新执行 `init --mode body`。

**同步蒙版。** 把人物做成白色，背景做成黑色，边缘可有灰度。在 `init` 中加 `--masks media/a-mask.mp4 media/b-mask.mp4`，按输入顺序一一对应。也可以在已有工程中设置 `"mode": "body"`，给每一段增加 `"mask": "media/a-mask.mp4"` 等路径。蒙版需要匹配完整源片的长度、帧率、尺寸和方向。蒙版和画面应用同一套取景。示例工程演示这种做法，无需 ONNX。

**可选模型。** 在同一虚拟环境中安装额外依赖。需要时从 [Robust Video Matting 官方发行页](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0)自行取得 `rvm_mobilenetv3_fp32.onnx` 并放入 `models` 目录。先阅读上游使用条款，确认适合自己的用途。工具不会下载模型。以下命令假定已有两段视频和音乐。

```bash
python -m pip install -r requirements-rvm.txt
python beatmix.py doctor --rvm models/rvm_mobilenetv3_fp32.onnx
python beatmix.py init media/a.mp4 media/b.mp4 --music media/song.mp3 --bpm 120 --mode body --out body.json
python beatmix.py check body.json --rvm models/rvm_mobilenetv3_fp32.onnx
python beatmix.py render body.json --rvm models/rvm_mobilenetv3_fp32.onnx --out body-export
```

逐段指定的 `mask` 优先于模型。模型返回前景，可能包含多位表演者。`"isolate": true` 只保留 `center` 点所在的连通区。多人重叠、快速甩发或白袖贴灯墙时，先检查蒙版，必要时手工修正。单纯给人物身上做扫光不会自动完成变装。

- `center` 是输出画布中的起光点 `[x,y]`，比如 `[0.5,0.45]`。`head` 是保护圆 `[眼位横比,眼位纵比,半径占画高比例]`。按各机位实际位置填写，尤其注意近景。
- `shape` 可选 `round`、`sweep`、`heart`，`direction` 为 1 或 -1。`effect` 可选 `echo`、`glass`、`heart`、`wings`，在该镜头的第一拍触发。需要遮罩的效果请只放在值得强调的几拍。
- `transition.pre` 和 `post` 是母版帧数。`backing` 为 `hold` 时旧机位以最后一张底板过渡，`live` 需额外尾帧，`clean` 则在新镜头另给 `clean` 静态背景图路径，尺寸与输出相同。主动作始终按原速展示。
- 提亮主体可试 `"lift": 3, "detail": 0.2`，需要人物蒙版。高级函数如轨迹火花、透视相框和局部黑位校正见[画面指南](picture.md)。这些函数需要自己的轨迹和遮罩，未填写的效果不会自动加入。

## 素材兼容性

- 优先使用本地 H.264 MP4、方形像素、恒定帧率、SDR 素材和常用 WAV、MP3、M4A 音轨。使用同一组帧率。可选组合包括24 与 48，25 与 50，30 与 60，或 24000/1001 与 48000/1001，30000/1001 与 60000/1001。每组选择较高帧率为母版，较低帧率为分享版。低帧率源片保留原有曝光间隔，未做运动插帧。
- 如果手机素材时间戳不均匀，先在剪辑软件中转换为相容的恒帧率。在确定目标应为 30 fps 时，也可用下面的命令生成**新文件**。转换会按时间戳重采样，可能重复或舍弃画面。请先复看，再重新标注入点与蒙版。
- HDR 需先正确转为 SDR。色彩敏感项目应以调色软件中的原片与导出对照。画面已经在外部软件合成时，可只用[检查和交付工具](runbook.md#验收与交付)。

```bash
ffmpeg -n -i media/input.mp4 -vf fps=30 -an -c:v libx264 -crf 16 -pix_fmt yuv420p media/constant.mp4
```

## 遇到问题

| 现象 | 处理 |
| --- | --- |
| `doctor` 找不到工具 | 在执行剪辑的同一终端运行 `ffmpeg -version` 和 `ffprobe -version`。检查激活的 Python 和依赖。 |
| 缺少 `cv2` 或 NumPy | 使用同一个 Python 运行 `python -m pip install -r requirements.txt`。避免在同一环境混装多个 OpenCV 发行包。 |
| `source overrun` 或 `not enough native frames` | 检查入点前后余量。减少每镜头拍数、换长片段或缩短过渡，再校验。 |
| 检测到意外黑场、定格或音轨偏移 | 复看片头片尾和报告标出的时间窗。刻意渐隐也会触发检查，详见[验收](runbook.md#验收与交付)。 |
| 已有输出目录 | 换一个新名字，程序不会覆盖已完成的作品。 |
| 文件超限 | `render --cap-mb 50` 可限制单个交付文件大小，含 ZIP。若仍超限，降低分辨率或重新调整预算。 |

命令退出码 0 表示执行完成，1 表示输入或执行出错。参数错误会返回 2，`render` 已生成文件但含技术复查项也返回 2。查看 `report.json` 的 `review` 和每版的 `listen_again`。成片检查仍要带声看完整段。

报告中 `sound_windows[].frame` 与 `listen_again` 用母版帧号，帧率见 `cue_fps`。`time_s` 是秒，`output_frame` 是当前导出版本的帧号。比如 1.5 秒对应 60 fps 母版第 90 帧和 30 fps 分享版第 45 帧，从 0 起算。无法整帧对应时 `output_frame` 留空。

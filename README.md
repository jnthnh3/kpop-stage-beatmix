# K-pop Stage Beatmix

[English](README.en.md) · [剪辑方法](SKILL.md) · [剪辑表示例](examples/edit.json) · [MIT](LICENSE)

一套可以直接试剪的舞台混剪方法。把不同场次的同一个动作接起来，让衣服在鼓点上变化，同时保留原速舞步。既可以作为 AI 助手的 Skill，也可以直接在电脑上运行。

![离线示例画面，蓝色棱镜经过碎镜转场变成金色，再转为紫色光翼](assets/preview.jpg)

**只想看方法？** 从[取景和动作对位](references/picture.md)、[重拍与收尾](references/rhythm.md)、[常见问题和改法](references/revision.md)开始。

**想先看到效果？** 下面的示例用代码生成三段短视频、同步灰度蒙版和一首 120 BPM 的短配乐。安装依赖后可以离线运行，无需账号、API 密钥或人像模型。上图取自示例。

## 1 · 安装

下载 ZIP 并解压，或克隆仓库。打开包含 `beatmix.py` 的目录。建议用 64 位 **Python 3.12**，依赖清单面向 Python 3.10 至 3.13。另装包含 FFmpeg、FFprobe、libx264 和 AAC 的 [FFmpeg 完整发行版](https://ffmpeg.org/download.html)，推荐 6 或更新版本。

- Windows 可以从上述下载页选 Windows 构建，将两个可执行文件所在的 `bin` 目录加入 PATH，重新打开终端。
- macOS 装有 Homebrew 时可用 `brew install ffmpeg`。
- Ubuntu 可用 `sudo apt install ffmpeg python3-venv`。

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python beatmix.py doctor
python beatmix.py demo --out demo-output
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe beatmix.py doctor
.\.venv\Scripts\python.exe beatmix.py demo --out demo-output
```

Windows 后面的命令也用 `.\.venv\Scripts\python.exe` 替代 `python`。如果 FFmpeg 不在 PATH，可分别将环境变量 `FFMPEG`、`FFPROBE` 指向两个可执行文件的完整路径。

## 2 · 看示例，改一次剪点

打开 `demo-output/master.mp4`。这段 6 秒竖屏小样用同一颗转动的棱镜演示动作匹配、轮廓扩散、碎镜和光翼。示例用 360 × 640 便于试跑。

| 生成的文件 | 用途 |
| --- | --- |
| `inputs/` 和 `edit.json` | 可重复使用的输入与剪辑表 |
| `master.mp4`、`share.mp4` | 60 帧母版和 30 帧分享版 |
| `phone.zip` | 解压得到可本地分享的 `video.mp4` |
| `report.json`、`trace.csv` | 检查音画时间、鼓头、黑场和实际取帧 |

可以打开 `demo-output/edit.json`，把第二个镜头的 `"shape": "sweep"` 改成 `"shape": "round"`。如果想试早两帧入画，把该段 `first` 从 12 改为 10。再按平台运行下面两条命令。

**macOS / Linux**（已激活虚拟环境）

```bash
python beatmix.py check demo-output/edit.json
python beatmix.py render demo-output/edit.json --out revised
```

**Windows PowerShell** 不需要激活环境，直接用：

```powershell
.\.venv\Scripts\python.exe beatmix.py check demo-output/edit.json
.\.venv\Scripts\python.exe beatmix.py render demo-output/edit.json --out revised
```

对比 `revised/master.mp4` 和第一版，并查看 `revised/report.json`。每次用新的输出目录。真实片段的帧率和分辨率由素材及剪辑表决定。

## 3 · 换自己的素材

在 `media` 目录放两段同舞步视频 `a.mp4`、`b.mp4` 和一段音乐 `song.mp3`。先用约 120 BPM 的歌曲试跑时，可各准备 3 秒以上的视频和 6 秒以上的音乐。

```bash
python beatmix.py beats media/song.mp3
python beatmix.py init media/a.mp4 media/b.mp4 --music media/song.mp3 --bpm 120 --beats 4 --size 1080x1920 --out edit.json
python beatmix.py check edit.json
python beatmix.py render edit.json --out export
```

`beats` 给出试听用的节奏和起拍候选，已知 BPM 时可跳过。`init` 按输入顺序和节奏生成初稿，不会自动确认成员身份、选出相同舞步或替你删掉台标。把 BPM 换成实际值，在剪辑表里调整每段的入点和构图，然后看一次原速效果。

- 默认 `light` 只需本地视频和配乐。`cut` 做干净切换。`body` 从人物轮廓换装，需要对应的灰度蒙版或可选 RVM 模型。现成蒙版用 `--masks` 按原片顺序传入。详见[输入格式、取景、蒙版与进阶参数](references/project.md)。
- 使用同一帧率系列的恒帧率 SDR 素材，例如 30 和 60。手机可变帧率、HDR 或混合时基先看[素材兼容性](references/project.md#素材兼容性)。不要靠修改视频速度解决动作错位。
- 没有视频剪辑经验也可先试 `demo`。需要手动细调、补鼓、验证与局部重做时看[执行与交付](references/runbook.md)。

### 试一次轮廓换装

跑完第 2 步的示例后，用其中两段视频和各自的蒙版试剪。120 BPM 下每拍半秒，两个镜头各三拍，正好三秒。`--masks` 会启用轮廓模式。

```bash
python beatmix.py init demo-output/inputs/shot1.mp4 demo-output/inputs/shot2.mp4 --masks demo-output/inputs/mask1.mp4 demo-output/inputs/mask2.mp4 --music demo-output/inputs/pulse.wav --bpm 120 --beats 3 --in-points 0.7 0.2 --size 360x640 --out swap.json
python beatmix.py check swap.json
python beatmix.py render swap.json --out swap-output
```

## 作为 Skill 使用

将解压后包含 `SKILL.md` 的完整目录命名为 `kpop-stage-beatmix`。例如使用 [Codex](https://developers.openai.com/codex/skills/) 时，放在项目内的 `.agents/skills/kpop-stage-beatmix/` 或用户目录下的 `.agents/skills/kpop-stage-beatmix/`。保留脚本和参考资料，按上面的安装步骤配置 Python。下面是一条给助手的示例指令。

> 使用 $kpop-stage-beatmix，按 120 BPM 把 media 下的两场直拍剪成竖屏。先给我看抬手处的入点选择，保持原速，用同一手势换装，结尾留出表情。

## 检查与许可

`python scripts/selftest.py` 检查动作对位和特效等基础逻辑。`python scripts/selftest.py --media .` 还会生成短片，解码两版视频并检查 ZIP。退出码和排错见[项目指南](references/project.md#遇到问题)。

代码与文档按 [MIT](LICENSE) 分享。使用自己有权使用的素材。外部视频、歌曲、第三方软件和可选模型各有其授权条件，不随本项目提供。

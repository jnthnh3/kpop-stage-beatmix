# 执行与交付

## 入口与依赖

下载后先按[安装与快速开始](../README.md)创建独立 Python 环境，在项目根目录运行 `python beatmix.py doctor`。首次试用运行 `python beatmix.py demo --out demo-output`。从已有舞台视频和音乐制作时见[视频剪辑表](project.md)。本页其余部分适合只使用某个模块、对接自有剪辑软件或检查渲染记录。

示例从仓库根目录执行。素材、设置和输出均可另选位置，路径包含空格时加引号。FFmpeg 与 FFprobe 从 PATH 查找，也可分别设置 `FFMPEG`、`FFPROBE` 为可执行文件的完整路径。基础流程用 NumPy、OpenCV 和 FFmpeg。需要人像蒙版时可用同步的灰度视频，启用可选 RVM 推理时才另装 ONNX Runtime 并提供兼容的 FP32 模型。

## 从可用素材到取帧

1. 按场次记录发布页、作者、机位、曲目段落、帧率、时基、尺寸、有效像素、颜色、授权状态及可用片段。先看缩略图、再看低清全动作、最后读取候选高清片段。公开可访问不代表可以任意转载或商用。需要登录、无权使用或链接不可用时优先换合法来源。
2. 从长 GOP 取片时从前一个关键帧顺序解码，加足重排余量、抠像预热和转场借帧。若服务允许字节范围请求，检查 206、Content-Range、总长度与版本一致性，保存索引和已到齐的区间。MP4 头部需完整元数据和第一帧，不能用文件的逻辑长度证明数据齐全。签名过期时回原发布页获取有效地址并复核同一版本，别记录私密参数。遇缺包、变体不符或错误帧先补齐再严格解码。无法稳定按段取材时改用完整可用文件。
3. 代理片和高清片常有首帧或抽帧相位差。每个机位在开头、中段、结尾分别取相邻原生帧缩小比对，校正到真实时间戳并看手势。偏差变化就拆段。严查解码错误，必要时从上一个关键帧再解码选段并比较像素。禁止用静止末帧填补缺失的主体动作。
4. 按[取景与人物特效](picture.md)选好连续动作和转场。剪辑软件也可以只用下面的校拍、取材检查与交付验证。工具不会替你辨认成员或自动判断哪一个表情最好。

## 剪辑表

下例是供 `mixclock.py` 与 `musicfit.py` 使用的四秒时间线。直接剪 MP4 时请改用 [完整工程范例](../examples/edit.json)，里面还有文件路径和取景参数。主时间线从 0 起，区间包含开始帧、不包含结束帧。

```json
{
  "fps": 60, "share_fps": 30, "frames": 240, "sample_rate": 48000,
  "clips": [
    {"at": 0, "source": "a", "first": 10, "fps": 30, "source_frames": 55},
    {"at": 60, "source": "b", "first": 20, "fps": 60, "source_frames": 86,
     "gesture": "伸手换装", "transition": {"pre": 8, "post": 20, "backing": "live"}},
    {"at": 120, "source": "c", "first": 10, "fps": 30, "source_frames": 76,
     "gesture": "转头", "transition": {"pre": 10, "post": 18, "backing": "clean"}}
  ],
  "cues": [[30,"起势"],[60,"伸手"],[90,"拍手"],[120,"转头"],[150,"落脚"]],
  "punches": [[30,0.45],[60,0.9],[90,0.52],[120,1.0],[150,0.85]],
  "ending": {"last_hit": 150, "music_end": 180, "fade_start": 199},
  "music": [[0,0],[48480,60],[95520,120],[144000,180]],
  "speed_limits": [0.95,1.05]
}
```

- `at` 是主时间线切入帧。`first` 是该机位第一张主画面的原生显示帧号，`source_frames` 也是原生单位。`cues` 标主时间线帧和动作。帧率可写 `"60000/1001"`。工具支持原生帧率整除母版、分享版等距抽取的恒帧率结构，含 30 与 60。VFR 和不整除的帧率先按实际 PTS 另建映射，勿将 29.97 当 30。
- `transition` 写在新镜头。主时间线预借 `pre` 格新衣服，鼓头起 `post` 格内完成展开。背景 `live` 继续借旧机位，`hold` 仅保留上一个空舞台底板，`clean` 使用独立干净背景。程序按分辨率无关的时间换算，给出含借帧的原生半开区间 `native_ranges`。额外的抠像预热、长拖尾与跨镜头粒子另加余量。多道转场互相覆盖时先缩短或另用分层时间线。
- 60 帧母版中每张 30 帧主画面连续占两格，原生 60 帧段逐帧推进。拍点剪口须能在两版显示。确认源片本身重复时才填 `duplicates` 及 `duplicate_evidence`，不可把自然停顿作为重复帧。可用 `match: true` 标记人工复核过的短镜头。
- `music` 是裁好后 PCM 的采样号与主时间线帧号，首尾锚点都要有。速度为源采样跨度除以目标采样跨度，绝对位置各自取整。每次改拍点都重新核对。无调速可省略 `music` 并直接使用已对齐音轨。使用短底乐时的 `ending.music_end` 与补鼓参数见[重拍与片尾](rhythm.md)。自然全长混音可省略 `ending` 和 `punches`。
- `--actual` 读取真实渲染记录，每格在解码或读取底板时写下实际主体来源，列为 `frame,source,native`。建议加 `camera` 列，填实际取景矩阵的稳定序列值或摘要，检查重复显示同一原生帧时取景有无变化。转场的辅助层另记。不可把计划表复制成实测日志。
- `--changed` 按 0 起算镜头序号，可重复传入。示例改第 2 个镜头时保守重做 `[52,138)`。该范围包括下次切换的舞台展开，若使用独立干净背景且确实不依赖旧机位，展开段可复用。若剪点移动，取新旧范围并集，重查跟踪、校拍、两边余量及后段是否平移。

```bash
python "scripts/mixclock.py" plan.json --out work/expected.csv --changed 1
python "scripts/mixclock.py" plan.json --actual work/render.csv
```

## 从已有帧序列导出

先看干净粗剪，再做带声全长校样，最后从高清底板合成。音画分开保存，方便只重做声音或个别镜头。若已有剪辑软件导出的 MP4 可直接进入验收。

内置导出器读取从 `000000.bgr` 开始的六位编号原始 BGR24 文件，逐帧 H×W×3、uint8、连续无填充。输入是已经完成色彩管理的 SDR BT.709 画面和完整 48 kHz 双声道 PCM16 文件。每次写到新文件，缓存放本项目的独立目录。

```bash
python "scripts/deliver.py" encode plan.json work/master work/final.wav hd.mp4 --size 1080x1920 --cache work/enc
python "scripts/deliver.py" encode plan.json work/master work/final.wav share.mp4 --size 1080x1920 --cache work/enc --share
```

- `--share` 取相同母版的等距帧，不能用已经压缩过的成片再放大。输出 H.264 High、yuv420p、AAC 和 faststart。默认 CRF 14 或 16，设定的码率是上限。需要限制附件时加 `--cap-mb`，按十进制 MB 留出音频、封装和短段余量。再用实际文件核验，必要时下调 `--kbps`。不要把某个服务的单文件限制写死到所有项目。
- `--chunk-seconds` 默认 1.2 秒。片段按原始像素内容、编码参数和工具版本索引，重试先检查缓存。帧变了只重编相应片段，单改配乐可复用视频。统一每段时基，按精确帧数写长度，最终只封装一次整段 AAC，避免拼接多段预卷。发现损坏片段时使用新的缓存目录重编并复查。
- 颜色检查应覆盖矩阵、色域和传递曲线三项。用真实原片判断，不能把 HDR 错标成 SDR。按容器和 H.264 码流回读，避免只写了矩阵。帧率、音画起点和总时长均按实际导出核验。

## 验收与交付

```bash
python "scripts/verify_mix.py" hd.mp4 --plan plan.json --size 1080x1920 --mix work/final.wav --delivery
python "scripts/verify_mix.py" share.mp4 --plan plan.json --share --size 1080x1920 --mix work/final.wav --delivery
python "scripts/deliver.py" pack hd.mp4 share.mp4 phone.zip --stem video --cover cover.jpg --credits credits.md
```

1. `verify_mix.py` 用于有声剪辑。逐版解码，核对每个 PTS、帧数、首尾、黑场、停帧及音轨。`--delivery` 增查 SDR 手机规格、faststart、响度及编码后真峰值。省略 `--plan` 无法验证预期节拍和时长，省略 `--mix` 无法测混音偏移。退出 1 是输入或执行错误，2 表示有 `review`。退出 0 也要回听 `listen_again` 并目检。
2. `lag_ms` 是编码后声音与最终 PCM 的局部时差。`cut_attacks_ms` 按剪辑表顺序报告较宽窗口的最强起音，空值不算通过。单看波形不能证明每个动作准。抽检动作与声画，特别是强光、遮脸、变装顶点与快速挥手。比较未压缩帧和解码帧同一位置的发丝、眼睛与细节，优先看压缩误差最大的片段。
3. 正常渐黑可能命中检测。仅在 `ending.fade_start` 之后、接触末帧且不超过约 0.18 秒的黑尾才列为 `terminal_fade`。人工复看片尾表情与尾音后才能用 `--accept-tail` 确认。结果仍保留原始命中，片中黑场、定格和音轨问题继续报出。
4. `pack` 在本地检查两版时长、起点与 AAC 内容相同，生成短文件名 MP4 的 ZIP 并解压逐字节比对。封面、署名可选，封面取清晰无遮挡的交付帧。交付在原对话附可下载的实际文件，核对附件和原件。若应用只提供缓存预览，给 ZIP 并说明在系统文件管理中解压后分享 MP4。不要自行发布公开链接。

# OmniVoice TTS Demo

基于 [OmniVoice](https://github.com/k2-fsa/OmniVoice) 的文字转语音演示脚本，支持 GPU 加速，提供三种音色模式。

## 环境要求

- Python 3.10+
- NVIDIA GPU（RTX 系列推荐，驱动支持 CUDA 12.8+）

## 安装

```bash
# 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate

# 安装 PyTorch（CUDA 12.8）
pip install torch==2.11.0+cu128 torchaudio==2.11.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128

# 安装 OmniVoice 及其他依赖
pip install omnivoice scipy
```

> 如果下载模型时连不上 HuggingFace，可设置镜像：
> ```powershell
> $env:HF_ENDPOINT = "https://hf-mirror.com"
> ```

## 使用方法

1. 在 `input.txt` 中写入要合成的文本

2. 打开 `tts_demo.py`，在配置区选择模式并调整参数：

```python
# 模式选择: "auto" | "design" | "clone"
MODE = "design"

# Voice Design：通过属性描述定制音色
INSTRUCT = "female, young adult, low pitch, 四川话"
```

3. 运行脚本：

```bash
python tts_demo.py
```

4. 输出音频保存为 `out.wav`（24 kHz）

---

## 三种音色模式

### 🎲 Auto — 自动音色

```python
MODE = "auto"
```

模型随机选择一个合适的音色，无需任何配置。

---

### 🎨 Voice Design — 音色设计

```python
MODE     = "design"
INSTRUCT = "female, young adult, low pitch"
```

通过文字属性描述生成音色，无需参考音频。属性用逗号分隔，可自由组合：

| 类别 | 可选值 |
|------|--------|
| 性别 | `male` / `female` |
| 年龄 | `child` / `teenager` / `young adult` / `middle-aged` / `elderly` |
| 音调 | `very low pitch` / `low pitch` / `moderate pitch` / `high pitch` / `very high pitch` |
| 风格 | `whisper`（耳语） |
| 中文方言 | `四川话` / `东北话` / `河南话` / `陕西话` / `贵州话` / `云南话` / `桂林话` / `济南话` / `石家庄话` / `甘肃话` / `宁夏话` / `青岛话` |
| 英语口音 | `american accent` / `british accent` / `australian accent` / `canadian accent` / `indian accent` / `chinese accent` 等 |

> **示例**：`"女，中年，低音调，四川话"` 或 `"female, young adult, 四川话"` 均可，支持中英文混写。

---

### 🎤 Voice Clone — 声音克隆

```python
MODE      = "clone"
REF_AUDIO = "ref.wav"   # 3~10 秒参考音频
REF_TEXT  = ""          # 留空则自动 Whisper 识别；填写可加速推理
```

克隆参考音频中的音色。参考音频建议使用 3~10 秒的清晰录音。

---

## 生成参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `NUM_STEP` | 扩散步数，越大质量越高 | `32` |
| `SPEED` | 语速系数，`>1` 加速，`<1` 减速 | `1.0` |
| `OUTPUT_PATH` | 输出文件路径 | `out.wav` |

## 性能参考

在 RTX 4080 SUPER 上，使用 `float16`：

- ~43 汉字/秒（`NUM_STEP=32`）
- 模型加载约 5 秒（二次运行走缓存，更快）

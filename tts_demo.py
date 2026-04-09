"""
OmniVoice TTS 演示脚本 —— 支持三种音色模式：

  模式 1: AUTO   —— 模型自动选择音色（默认）
  模式 2: DESIGN —— 通过属性描述定制音色（无需参考音频）
  模式 3: CLONE  —— 声音克隆（需提供参考音频 + 文本）

【Voice Design 可用属性】
  性别:   male / female  （男 / 女）
  年龄:   child / teenager / young adult / middle-aged / elderly
          （儿童 / 少年 / 青年 / 中年 / 老年）
  音调:   very low pitch / low pitch / moderate pitch / high pitch / very high pitch
          （极低音调 / 低音调 / 中音调 / 高音调 / 极高音调）
  风格:   whisper（耳语）
  英语口音（仅英文生效）:
          american accent / british accent / australian accent / canadian accent /
          indian accent / chinese accent / korean accent / japanese accent
  中文方言（仅中文生效）:
          河南话 / 陕西话 / 四川话 / 贵州话 / 云南话 / 桂林话
          济南话 / 石家庄话 / 甘肃话 / 宁夏话 / 青岛话 / 东北话

【说明】
  - 属性用逗号分隔，可跨类别自由组合，例如 "female, young adult, 四川话"
  - 同一类别只能选一个属性
  - 支持中英文混写，模型自动规范化
  - 首次运行会从 Hugging Face 下载模型（约几 GB），如连不上可设置：
      set HF_ENDPOINT=https://hf-mirror.com
"""

import re
import time
import torch
import scipy.io.wavfile as wavfile
from omnivoice import OmniVoice

# ============================================================
# ★ 在这里配置你的选项 ★
# ============================================================

# 模式选择: "auto" | "design" | "clone"
MODE = "design"

# 【DESIGN 模式】音色描述字符串（参考上方属性列表）
INSTRUCT = "female, young adult, low pitch, 四川话"

# 【CLONE 模式】参考音频路径 + 对应文字（ref_text 可留空，自动 Whisper 识别）
REF_AUDIO = "ref.wav"
REF_TEXT  = ""          # 留空则自动识别；填写可加速推理

# 生成参数
NUM_STEP = 32           # 扩散步数，16 更快但质量稍低
SPEED    = 1.0          # 语速系数（>1 加速，<1 减速）

# 输出文件路径
OUTPUT_PATH = "out.wav"

# ============================================================


def main() -> None:
    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype      = torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"Loading model on {device_map} ({dtype}) ...")

    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map=device_map,
        dtype=dtype,
    )

    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read().strip()

    zh_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    unit = f"{zh_chars} 汉字" if zh_chars > 0 else f"{len(text)} chars"

    # 根据模式构建 generate() 参数
    generate_kwargs: dict = dict(
        text     = text,
        num_step = NUM_STEP,
        speed    = SPEED,
    )

    if MODE == "design":
        generate_kwargs["instruct"] = INSTRUCT
        mode_desc = f"Voice Design  →  \"{INSTRUCT}\""
    elif MODE == "clone":
        generate_kwargs["ref_audio"] = REF_AUDIO
        if REF_TEXT:
            generate_kwargs["ref_text"] = REF_TEXT
        mode_desc = f"Voice Clone   →  {REF_AUDIO}"
    else:
        mode_desc = "Auto Voice"

    print(f"Mode:   {mode_desc}")
    print(f"Device: {device_map}")
    print(f"Text:   ({unit}) {text[:40]}{'...' if len(text) > 40 else ''}")
    print("Synthesizing ...")

    t0    = time.perf_counter()
    audio = model.generate(**generate_kwargs)
    elapsed = time.perf_counter() - t0

    speed_val = zh_chars / elapsed if zh_chars > 0 else len(text) / elapsed
    label     = "汉字/秒" if zh_chars > 0 else "chars/s"
    print(f"Done in {elapsed:.2f}s  ({speed_val:.1f} {label})")

    audio_np = audio[0].squeeze().cpu().float().numpy()
    wavfile.write(OUTPUT_PATH, 24000, audio_np)
    print(f"Saved: {OUTPUT_PATH} (24 kHz)")


if __name__ == "__main__":
    main()

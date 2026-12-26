"""Requests of the speed benchmark.  The voice is upstream's own example recording (3.5 s)."""

import json

SYSTEM = "You are a helpful assistant.<|endofprompt|>"
PROMPT_WAV = "asset/zero_shot_prompt.wav"  # in the upstream checkout
PROMPT_TEXT = SYSTEM + "希望你以后能够做的比我还好呦。"
CASES = {
    "short_zh": "今天天气真不错，我们一起去公园散步吧。",
    "medium_zh": "收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福，"
    "让我心中充满了甜蜜的快乐，笑容如花儿般绽放。",
    "short_en": "The quick brown fox jumps over the lazy dog near the river bank.",
    "medium_en": "Good morning everyone, and welcome to our weekly product meeting. Today we will review the roadmap, "
    "discuss customer feedback, and decide on our next steps together.",
    "long_zh": "人工智能正在深刻地改变我们的生活方式。"
    "从清晨醒来时智能音箱播报的天气，到通勤路上导航软件规划的最佳路线，"
    "再到工作中帮助我们整理资料的智能助手，技术已经悄悄融入了每一个角落。"
    "然而，真正打动人心的，从来不是冰冷的算法，而是它背后所承载的温度。"
    "一位远在他乡的母亲，可以用自己的声音为孩子录下睡前故事；"
    "一位失去声音的老人，也能够重新开口，对家人说一句我爱你。"
    "这正是语音合成技术的意义所在。它让声音跨越时间与距离，让每一份心意都能被听见。"
    "未来的路还很长，我们会继续努力，把更自然、更真实的声音带给每一个人。",
}
MIX = ("short_zh", "medium_zh", "short_en", "medium_en")  # of the load test


def cases(checkout: str) -> list[dict]:
    return [
        dict(id=name, mode="zero_shot", text=text, audio=f"{checkout}/{PROMPT_WAV}", prompt_text=PROMPT_TEXT, seed=0)
        for name, text in CASES.items()
    ]


def jobs(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sample(path: str, count: int) -> list[dict]:
    """Zero-shot jobs of the quality evaluation, evenly spread over its languages, lengths and voices."""
    pool = [j for j in jobs(path) if j["mode"] == "zero_shot"]
    return [pool[i * len(pool) // count] for i in range(count)]

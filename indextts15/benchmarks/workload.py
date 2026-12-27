"""Requests of the speed benchmark: eleven of them, each with twelve of the recordings that come with upstream."""

import json

SHORT_ZH = "今天天气真不错，我们一起去公园散步吧。"
MEDIUM_ZH = "收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福，让我心中充满了甜蜜的快乐，笑容如花儿般绽放。"
SHORT_EN = "The quick brown fox jumps over the lazy dog near the river bank."
MEDIUM_EN = (
    "Good morning everyone, and welcome to our weekly product meeting. Today we will review the roadmap, "
    "discuss customer feedback, and decide on our next steps together."
)
FEW_ZH = (
    "人工智能正在深刻地改变我们的生活方式。从清晨醒来时智能音箱播报的天气，到通勤路上导航软件规划的最佳路线，"
    "再到工作中帮助我们整理资料的智能助手，技术已经悄悄融入了每一个角落。然而，真正打动人心的，从来不是冰冷的算法，"
    "而是它背后所承载的温度。"
)
LONG_ZH = FEW_ZH + (
    "一位远在他乡的母亲，可以用自己的声音为孩子录下睡前故事；一位失去声音的老人，也能够重新开口，"
    "对家人说一句我爱你。这正是语音合成技术的意义所在。它让声音跨越时间与距离，让每一份心意都能被听见。"
    "未来的路还很长，我们会继续努力，把更自然、更真实的声音带给每一个人。"
)
LONGER_ZH = LONG_ZH + (
    "城市里有一家很小的书店，藏在老街的拐角处。店主是一位退休的语文老师，他记得每一位常客喜欢的作家，"
    "也记得谁上个月借走了哪一本诗集。下雨的时候，他会在门口放一把伞，上面写着，请随意取用。有人问他，这样会不会亏本，"
    "他笑着说，书店从来不是为了赚钱，而是为了让路过的人有个地方歇一歇。后来，附近的学校搬走了，老街也渐渐安静下来，"
    "可书店的灯每天晚上依然亮着。去年冬天，几个年轻人自发来帮忙整理书架，还录下了老人朗读的故事，放在网上，"
    "没想到有几十万人收听。春天来的时候，书店门口又排起了长队，老人站在窗边，看着那些陌生又熟悉的面孔，轻轻地说，"
    "原来大家都还记得这里。"
)
LONG_EN = (
    "Every city has its own sound. In the early morning you hear the first buses, the shutters of a bakery, and birds "
    "that have learned to sing above the traffic. By noon the streets are full of voices, and nobody notices the "
    "fountain in the square anymore. People who move away often say that they miss these small noises more than the "
    "famous buildings. A friend of mine records them on her phone wherever she travels. She has hundreds of short "
    "clips now, from markets, harbors and railway stations, and she can tell you exactly where each of them was made. "
    "When I asked her why she does not simply take pictures, she smiled and said that a picture shows you a place, "
    "but a sound takes you back to it. I have thought about that many times since then, and last summer I began to do "
    "the same."
)
# In upstream's checkout: 2 to 11 seconds, studio and phone, several of them acted
VOICES = [f"examples/voice_{i:02d}.wav" for i in (1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12)] + ["assets/jay_promptvn.wav"]
CASES = {  # text, number of recordings that are fused
    "short_zh": (SHORT_ZH, 1),
    "short_en": (SHORT_EN, 1),
    "medium_zh": (MEDIUM_ZH, 1),
    "medium_en": (MEDIUM_EN, 1),
    "fusion2_zh": (MEDIUM_ZH, 2),
    "fusion2_en": (MEDIUM_EN, 2),
    "fusion5_zh": (MEDIUM_ZH, 5),
    "few_zh": (FEW_ZH, 1),
    "long_zh": (LONG_ZH, 1),
    "long_en": (LONG_EN, 1),
    "longer_zh": (LONGER_ZH, 1),
}
MIX = ("short_zh", "medium_zh", "short_en", "medium_en")  # of the load test


def request(case: str, number: int) -> dict:
    """The recordings change with the number, and every one has its own seed"""
    text, voices = CASES[case]
    audio = [VOICES[(number + 5 * k) % len(VOICES)] for k in range(voices)]
    return dict(id=case, text=text, audio=audio, seed=100 + number)


def jobs(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

# Ultrafast TTS engine

Inference engines for open text-to-speech models, each written for one model and one NVIDIA GPU: the speech of the
original, in a fraction of the time. Every engine comes with an HTTP service.

| Engine | Model | A sentence of 4 seconds takes | Against the original code |
| --- | --- | --- | --- |
| [cosyvoice3](cosyvoice3) | [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | 91 ms | 22 to 50 times faster than its default configuration, 7 to 13 times faster than with vLLM, 6 to 13 times faster than with vLLM and TensorRT |

Measured on an RTX 4090, one request at a time, HTTP included. Each directory stands on its own, with its README,
installer, tests and measurements.

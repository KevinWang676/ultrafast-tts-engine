# Ultrafast TTS engine

Inference engines for open text-to-speech models, each written for one model and one NVIDIA GPU: the speech of the
original, in a fraction of the time. Every engine comes with an HTTP service.

| Engine | Model | A sentence of 4 seconds takes | Speed compared with |
| --- | --- | --- | --- |
| [cosyvoice3](cosyvoice3) | [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | 91 ms | the original code: 22 to 50 times faster than in its default configuration, 7 to 13 times faster than with vLLM, 6 to 13 times faster than with vLLM and TensorRT |
| [indextts15](indextts15) | [IndexTTS-1.5](https://huggingface.co/IndexTeam/IndexTTS-1.5) | 36 ms | [index-tts-vllm](https://github.com/Ksuriuri/index-tts-vllm), the original code with vLLM: 9.3 to 12 times faster than release 1.0 for single sentences and 14 to 25 times for longer texts, 7 to 9 and 10 to 18 times faster than the branch `master` |

Measured on an RTX 4090, one request at a time, HTTP included. Each directory stands on its own, with its README,
installer, tests and measurements.

**bilibili Index Inside.** The engine for IndexTTS-1.5 comes with two files that are a secondary development based on the
bilibili Index-TTS model. The licence of this model permits non-commercial use; commercial use needs bilibili's written
permission: [Licences](indextts15/README.md#licences).

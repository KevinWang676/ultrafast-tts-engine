# CosyVoice 3 inference engine

An inference engine for [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512), a model
that speaks any text with the voice of a short recording. It runs on one NVIDIA GPU and comes with an HTTP service.

* **Speed:** a request takes 91 ms for a short sentence and 0.48 s for a paragraph of 52 seconds. That is 22 to 50 times
  faster than [upstream](https://github.com/QwenAudio/CosyVoice) in its default configuration, 7 to 13 times faster than
  upstream with vLLM, and 6 to 13 times faster than with vLLM and TensorRT. Many requests at a time: up to 100 seconds of
  speech per second, 115 with a known voice; upstream reaches 29 with vLLM and TensorRT.
* **Quality:** every stage agrees with upstream's own code up to rounding. In an automatic comparison of 4,372 clips with
  2,928 of upstream, recognition errors, similarity of the voice, predicted naturalness and duration stayed within limits
  that had been set beforehand.
* **Memory:** about 6.4 GiB of GPU memory when idle, as much as upstream in its default configuration, and 2 GiB more for
  unusually long segments; 5 GB of RAM.

Everything was measured on one type of computer: an RTX 4090 (a version with 48 GB, of which the engine uses at most 9),
driver 595.71, ten cores of a Xeon Gold 6530, Ubuntu 22.04. Other cards and WSL2 have not been tested. The quality was
evaluated for Chinese and English. The service returns finished files, it does not stream.

## Quick start

Needs Linux (x86-64), an NVIDIA GPU with 10 GB of free memory, a driver for CUDA 12.8 or newer, and Python 3.11. The
installation takes 12 GB of disk space, and 9 GB more while it runs; half of that stays in pip's cache until
`.venv/bin/pip cache purge`.

```bash
git clone https://github.com/KevinWang676/ultrafast-tts-engine.git
cd ultrafast-tts-engine/cosyvoice3
deploy/install.sh                                  # Python environment, model and other files: downloads 8.7 GB
(umask 077; openssl rand -hex 32 > api_key)        # a key that clients have to know
VOICE_SERVICE_API_KEY_FILE=api_key deploy/run.sh   # serves on port 8001 until Ctrl+C; restarts after a failure
```

The service answers 15 to 20 seconds after the start (30 to 35 the first time, when it compiles its kernels), after it has
synthesised two test sentences. A request needs a recording of the voice, best 3 to 10 seconds long, and its transcript.
Only use voices of people who have agreed to it. In a second terminal, in the same directory:

```bash
curl -f -o out.wav -H "Authorization: Bearer $(cat api_key)" -F prompt_audio=@voice.wav \
     --form-string "prompt_text=What is said in voice.wav." --form-string "tts_text=Hello! This is a first test." \
     http://127.0.0.1:8001/tts_zeroshot_file
```

If something is wrong with a request, the service's log has the reason.

The installer only downloads what is missing, continues where it was interrupted, and compares every file with the version
that was tested. If you have the model already, name its directory: `deploy/install.sh MODEL_DIR`, and set
`COSYVOICE_MODEL_DIR` to it for the service. Without a system-wide Python 3.11: `conda create -y -p .python python=3.11`,
then `PYTHON=.python/bin/python deploy/install.sh`. Mirrors: `HF_ENDPOINT` for Hugging Face, `PIP_INDEX_URL` for PyPI,
`RELEASE_URL` for the release of this repository.

## HTTP interface

| Route | Body | |
| --- | --- | --- |
| `POST /tts_zeroshot_file` | form: `tts_text`, `prompt_audio` (file), `prompt_text` | speaks `tts_text` like the recording, of which `prompt_text` is the transcript |
| `POST /tts_zeroshot` | JSON: `tts_text`, `prompt_audio_url`, `prompt_text` | the same with the URL of a recording |
| `POST /tts_instruct2_file` | form: `tts_text`, `prompt_audio` (file), `instruct_text` | follows an instruction, such as "Please say this in a very happy tone." or "请用广东话表达。" |
| `POST /tts_instruct2` | JSON: `tts_text`, `prompt_audio_url`, `instruct_text` | the same with the URL of a recording |
| `POST /tts_crosslingual_file` | form: `tts_text`, `prompt_audio` (file) | for a text in another language than the recording; needs no transcript |
| `POST /tts_crosslingual` | JSON: `tts_text`, `prompt_audio_url` | the same with the URL of a recording |
| `POST /tts_sft` | | always 400: CosyVoice 3 has no built-in speakers |
| `GET /health` | | 200 as long as the engine works, otherwise 503; the only route that needs no key |
| `GET /metrics` | | counters in the text format of Prometheus |

All these fields are required. Optional ones:

* `speed`: 0.25 to 4, default 1.
* `response_format`: `wav` (default; 24 kHz, 16 bits, mono), `mp3` (64 kbit/s) or `opus` (Ogg, 32 kbit/s).
* `request_id`: 16 to 128 letters, digits, `-` and `_`, a new one for every request, for example a UUID. If the answer gets
  lost, the same request with the same id gets the result of the first attempt, which goes on even when the client has
  disconnected. Results are kept for up to 15 minutes. Without an id, a request ends when its client disconnects.

Recordings can have any format that FFmpeg or libsndfile reads, last 0.2 to 30 seconds and have up to 25 MB. One that was
loaded from a URL is used again for up to an hour, also if there is another file at this URL by then. Texts have up to 5,000
characters. Control tokens work as [in upstream](https://github.com/QwenAudio/CosyVoice/blob/main/example.py), for example
`[breath]`, `[laughter]`, `<strong>...</strong>`, and pinyin like `[j][ǐ]`.

| Status | Meaning |
| --- | --- |
| 200 | The audio file. `X-CosyVoice-Cache` tells what became of the `request_id`: `MISS` (first attempt), `HIT` (result of an earlier one), `BYPASS` (no id, or not a valid one). |
| 400 | This request cannot succeed: the recording is unusable or cannot be downloaded, the text is too long or has nothing that can be spoken, or `speed` is out of range. `detail` has the reason. |
| 401 | The header `Authorization: Bearer KEY` is missing or wrong. |
| 413 | The body is too large: more than about 1 MB as JSON, or an upload beyond the limit for recordings. |
| 422 | A field is missing or invalid. |
| 500 | An error in the service. The log has the details. |
| 503 | Overload, a time limit, a body that stops arriving for 30 seconds, a failure of the GPU, a shutdown, or no key configured. Another attempt may succeed. |

**Security.** By default, only programs on the same computer can reach the service. `COSYVOICE_HTTP_HOST=0.0.0.0` opens it
for others; as it speaks plain HTTP, put a proxy with TLS in front of it then. It downloads whatever `prompt_audio_url`
names, also from the internal network of its host, and it follows wherever the server behind that URL sends it. So give the
key only to applications that you trust with that. What such a server sends can do little harm: it is 25 MB at most, within
a minute, and nothing that would have to be decompressed, and other requests go on, however it comes. Only load model files
that the installer has checked: PyTorch before 2.10 has [a flaw](https://github.com/advisories/GHSA-63cw-57p8-fm3p) that lets
a manipulated file run code. Requests to the service cannot make use of it, because model files are only loaded at the start.

## Settings

Environment variables:

| Variable | Default | |
| --- | --- | --- |
| `VOICE_SERVICE_API_KEY`, `VOICE_SERVICE_API_KEY_FILE` | | the key, or a file that contains it; the file may change while the service runs |
| `COSYVOICE_HTTP_HOST`, `COSYVOICE_HTTP_PORT` | `127.0.0.1`, `8001` | with `0.0.0.0`, other computers can reach it, too |
| `COSYVOICE_MODEL_DIR` | `models/Fun-CosyVoice3-0.5B-2512` | published model |
| `COSYVOICE_ASSETS_DIR` | `assets` | draft network, rounding of the weights, grammars |
| `COSYVOICE_HTTP_MAX_CONCURRENCY` | 16 | requests in the engine at the same time |
| `COSYVOICE_HTTP_MAX_PENDING` | 32 | requests waiting for that or for their recording; more get 503 at once |
| `COSYVOICE_HTTP_QUEUE_WAIT_SECONDS`, `COSYVOICE_HTTP_TIMEOUT_SECONDS` | 120, 120 | longest wait, longest synthesis; then 503 |
| `COSYVOICE_TEXT_MAX_CHARS` | 5000 | longer texts get 400 |
| `COSYVOICE_PROMPT_AUDIO_MAX_BYTES` | 25 MiB | size of a recording, 1 to 64 MiB |
| `COSYVOICE_PROMPT_SAMPLE_RATE` | 0 | 0 uses recordings as they are; 16000 discards everything above 8 kHz first, as the servers in upstream's repository do |
| `COSYVOICE_PARALLEL_SEGMENTS` | 32 | text segments generated at the same time; 33 MiB of GPU memory each |
| `COSYVOICE_ATTEMPTS` | 3 | attempts for a segment that [fails in the model](#failed-segments); 1 delivers whatever comes, like upstream |
| `COSYVOICE_GPU_MEMORY_LIMIT_GB` | 10 | in GiB; the process never takes more from PyTorch's allocator |
| `COSYVOICE_STALL_SECONDS` | 30 | no progress for so long counts as a hang |
| `COSYVOICE_RESULT_CACHE_DIR` | `~/.cache/cosyvoice3-engine/results` | results for a second attempt with the same `request_id` |
| `COSYVOICE_RESULT_CACHE_TTL_SECONDS`, `..._MAX_FILES`, `..._MAX_BYTES` | 900, 1024, 512 MiB | how long and how many of them are kept |
| `COSYVOICE_PYTHON` | `.venv/bin/python` | interpreter used by `run.sh` |
| `CV3_CACHE_DIR` | `~/.cache/cosyvoice3-engine` | compiled kernels |

## Operation

* If the GPU reports an error, or nothing is completed for `COSYVOICE_STALL_SECONDS` although requests are waiting, the
  process ends, and `run.sh` starts a new one after 3 seconds. Only settings with invalid values end `run.sh` as well.
* The log has one line for every synthesis, with the time spent in each stage, and one for every request that fails, with
  the reason. What costs next to nothing, a `HIT` or an answer with 401 or 413, is only counted in `/metrics`, like all
  answers, by status.
* The process keeps about 6.4 GiB of GPU memory when idle. Unusually long segments (long texts without punctuation, slow
  speech) need 2 GiB more, however many there are, which is given back after five idle seconds. Other processes that fill
  the card in the meantime can make such requests fail with 503; the service recovers by itself.
* It needs 5 GB of RAM, and up to 0.3 GB more for recently used recordings that were given as URLs.
* Power management can cost latency, because the clocks drop between requests. `nvidia-smi` and, under Windows, the NVIDIA
  control panel have settings for that.
* WSL2 should work, but has not been tested: the engine only uses documented CUDA functions, measures at the start how many
  passes to submit at once, and flushes the driver's queue after every submission, which [another engine with the same
  design needed there](https://github.com/tuan3w/qwen-warp/issues/20). Hardware-accelerated GPU scheduling, a setting of
  Windows, [is recommended by
  NVIDIA](https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements).

### Failed segments

One or two segments in a hundred fail in the model itself, in upstream as well. Either they contain no speech, or the model
finds no end and is stopped at 20 speech tokens per text token; then the text is mostly incomplete or followed by noise. The
engine notices both, a mute segment by its level (`docs/results/mute.txt`), and makes the segment again with other random
numbers. After `COSYVOICE_ATTEMPTS` failures it delivers the last result. `cosyvoice_engine_attempts_mute` and
`cosyvoice_engine_attempts_no_end` count failed attempts, `cosyvoice_engine_segments_failed` segments without a good one.

The engine does not notice when the model ends too early. One or two segments in a thousand are shorter than half of their
usual length, also in upstream, and in some of them a part of the text is missing.

## Results

### Speed

One request at a time, WAV. The engine's times include HTTP and the upload of the recording; upstream's are those of the
Python call, without a server around it, on the same computer. In brackets: how many times faster the engine is per second
of speech, with a voice that it has not heard before.

| Text, length of the speech | Upstream, default | Upstream, vLLM | Upstream, vLLM + TensorRT | Engine, new voice | Engine, known voice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short sentence, Chinese, 4 s | 1,880 ms (21.8x) | 694 ms (7.5x) | 575 ms (6.1x) | 91 ms | 84 ms |
| Short sentence, English, 4 s | 2,119 ms (22.9x) | 757 ms (7.4x) | 614 ms (6.0x) | 94 ms | 89 ms |
| Long sentence, Chinese, 11 s | 4,720 ms (27.6x) | 1,394 ms (7.7x) | 1,369 ms (7.8x) | 180 ms | 172 ms |
| Long sentence, English, 10 s | 4,706 ms (27.4x) | 1,355 ms (7.3x) | 1,385 ms (7.4x) | 169 ms | 160 ms |
| Paragraph, Chinese, 52 s | 23,849 ms (49.6x) | 6,485 ms (13.1x) | 6,959 ms (13.5x) | 476 ms | 475 ms |
| 40 sentences with 40 voices, mean, 9 s | 5,458 ms (32.9x) | 1,382 ms (7.4x) | 1,355 ms (7.6x) | 165 ms | 153 ms |

As Opus, the same requests take 103 to 595 ms, 20 to 41 times less than upstream's default configuration with an ffmpeg call
for the encoding.

Many requests at a time. Seconds of speech made per second, and the median time of a request (the engine's again over HTTP,
and with encoding to Opus). Upstream analyses the voice again for every request. The requests are short and long sentences,
so that with few clients the median depends on chance:

| Clients | Upstream, default | Upstream, vLLM | Upstream, vLLM + TensorRT | Engine, new voices | Engine, known voice |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | | | 7.9 (0.99 s) | 46 (0.13 s) | 49 (0.15 s) |
| 2 | | | | 66 (0.23 s) | 71 (0.23 s) |
| 4 | 0.6 (34.2 s) | 14.8 (1.97 s) | 18.1 (1.49 s) | 85 (0.35 s) | 95 (0.31 s) |
| 8 | | | 21.9 (2.54 s) | 92 (0.61 s) | 104 (0.51 s) |
| 16 | | | 26.5 (4.05 s) | 100 (1.12 s) | 115 (0.97 s) |
| 32 | | | 28.8 (8.23 s) | 94 (2.25 s) | 110 (2.03 s) |

The final version was measured on two more computers of the same type. On the second one, a single request took up to 14 %
less time than in these tables, and many at a time made 10 to 24 % more speech per second (`docs/results/again_*.json`). On
the third one, with everything installed from GitHub, the engine was 28 to 53 times faster than upstream's default
configuration on that computer (`docs/results/third_*.json`).

The goal was a factor of 20. It is reached against upstream in its default configuration, and not against the two
accelerated ones, in which the language model is fast already. A twentieth of their time for a short sentence would be 29 to
38 ms, and the flow decoder alone takes 28 to 30 ms here, for the 2.8 · 10¹² operations in the matrix products that the
model prescribes. Getting further would take another model, for example one distilled to fewer steps, and with it another
voice quality.

Upstream's repository also has a runtime with TensorRT-LLM, which has not been measured here. For 16 sentences at a time on
an L20, [its description](https://github.com/QwenAudio/CosyVoice/blob/main/runtime/triton_trtllm/README.Cosyvoice3.md) gives
a real-time factor of 0.05, which is 20 seconds of speech per second.

### Quality

With the same input, every stage gives the same result as upstream's own code, up to rounding
(`docs/results/equivalence.txt`):

| | Engine | For comparison |
| --- | --- | --- |
| Text normalisation, splitting, text tokens | identical for 12,034 texts, nearly all of them random, except that [overlong segments](#differences-from-upstream) are divided | |
| Speech tokens of the voice prompt | all 4,554 identical, for 18 variants of two recordings | 3 to 9 differ, from run to run, when upstream computes them on the GPU |
| Speaker embedding | cosine similarity 1 - 4 · 10⁻¹¹ or better | |
| Language model, KL divergence of its predictions | 0.6 to 4 · 10⁻⁵ | 1.5 to 10 · 10⁻⁴ with bf16, which upstream uses with vLLM |
| Mel spectrogram, relative error | 0.4 to 0.8 · 10⁻³; for 97 seconds in one piece up to 1.7 · 10⁻³ | 3 to 6 · 10⁻³ in upstream's fp16 mode; for 97 seconds 9 · 10⁻³ |
| Waveform of the same spectrogram | 81 dB or better | 37 to 48 dB between two versions of upstream's libraries |

Speech tokens are drawn at random, so no two clips are alike, in upstream as well. Whether they are equally good was judged
by six other models: two speech recognisers, one that compares voices, and three that predict how natural people would find
a clip. (Two of them, Paraformer and ERes2NetV2, come from the makers of CosyVoice, but are not part of it.) 722 texts with
100 voices, Chinese and English, were spoken several times by upstream (2,928 clips) and by the engine (4,372 clips).
Differences to upstream with 95 % intervals; the limits had been set before:

| | Upstream | Engine, one attempt | Engine, default | Limit |
| --- | ---: | ---: | ---: | ---: |
| Recognition errors, % | 2.44 | -0.09 (-0.33 to +0.11) | -0.24 (-0.50 to -0.02) | +0.5 |
| - Chinese, characters | 2.23 | -0.09 (-0.45 to +0.21) | -0.20 (-0.61 to +0.13) | +0.5 |
| - English, words | 2.74 | -0.10 (-0.37 to +0.16) | -0.30 (-0.55 to -0.07) | +0.5 |
| Similarity of the voice to the recording | 0.830 | +0.001 (-0.001 to +0.004) | +0.004 (+0.001 to +0.007) | -0.01 |
| Naturalness, DNSMOS P.835 | 3.01 | +0.01 (-0.00 to +0.01) | +0.01 (-0.00 to +0.01) | -0.05 |
| Naturalness, DNSMOS P.808 | 3.74 | -0.00 (-0.01 to +0.01) | +0.00 (-0.00 to +0.01) | -0.05 |
| Naturalness, UTMOS22 | 3.37 | +0.01 (-0.01 to +0.02) | +0.01 (+0.00 to +0.03) | -0.05 |
| Length of the speech | 9.9 s | 1.008 (1.002 to 1.015) | 1.000 (0.994 to 1.006) | 0.97 to 1.03 |

"One attempt" is the optimisation alone. By default, the engine makes [failed segments](#failed-segments) again, which
upstream does not do. Both meet all limits, for Chinese and English separately as well (`docs/results/quality_*.txt`). These
files also list smaller groups, which had been excluded from the decision beforehand because they have too few clips;
`NOT ESTABLISHED` says that an interval reaches beyond a limit. The greatest deviation of a length, a ratio of 1.05 for 23
cross-lingual Chinese texts, was chance: with 2,116 clips it is 0.994 ± 0.005 (`docs/results/cross_lingual_lengths.txt`).

This is the second evaluation. In the first one, recognition errors in English missed the limit with one attempt, +0.25
(-0.10 to +0.61). The engine has been improved since then, but most of the change is chance: both evaluations together give
+0.07 (-0.20 to +0.35). An even earlier scoring did not count, because the engine had been given copies of the recordings
with 16 bits, and upstream the original files. `docs/ACCEPTANCE.md` has the whole story.

How often the model fails was measured separately, because failures are too rare for a small difference to show in that
table. Percentage of the segments in upstream, and how many percentage points the engine differs (± standard error):

| | 22 difficult texts | Engine | 99 ordinary texts | Engine |
| --- | ---: | ---: | ---: | ---: |
| No end | 13.4 | +0.11 ± 0.09 | 1.6 | -0.07 ± 0.03 |
| Mute | 9.3 | -0.05 ± 0.06 | 0.8 | -0.01 ± 0.02 |
| Shorter than half of the usual length | 0.6 | +0.005 ± 0.006 | 0.17 | -0.001 ± 0.002 |

`docs/results/failures.txt` has the details; the first two rows of the difficult texts are the mean of two measurements. An
earlier version, which rounded the weights of the language model to the nearest integers, did miss the end more often, by
+0.60 ± 0.17 for the difficult texts. (Mute: +0.24 ± 0.13.)

The speech was also compared by ear, informally: the listener could not tell the engine's from upstream's. There has been no
controlled listening test.

### Robustness

`benchmarks/robustness.py` attacks the running service. All its checks pass (`docs/results/robustness*.txt`):

* **Endurance.** 12 clients for three hours, many of them with new voices. Some send broken recordings, hang up, or send the
  same request twice. The 106,257 other requests were all answered, with 326 hours of speech in total. 49 of the clips are
  mute, and one ends much too early; the engine reports 116 segments in which the [model failed](#failed-segments) three
  times in a row. Latency, GPU memory, threads and open files stay level, and RAM levels off.
* **Overload.** Of 144 requests at once, with room for 48, 48 are served, and 96 are refused with 503 within 0.3 seconds.
* **Unusable input.** 39 kinds of broken recordings, odd texts and impossible parameters get a 4xx answer, or speech of
  sensible length. A file that takes minutes to decode is given up after 10 seconds, and does not slow down anybody else.
* **Shared card.** 23 minutes next to two processes that keep the GPU busy all the time: no error, but a short request takes
  0.27 instead of 0.09 seconds, because the card takes turns.
* **Little memory.** On a card on which another process leaves exactly 10 GB, the service starts and answers 16 requests
  with unusually long segments at a time (`docs/results/engine_memory.txt`). It takes up to 8.9 GB for that.

## How it works

One process, one GPU stream, no inference framework. The three networks run mostly in kernels written for this model
(`cv3/kernels`), compiled at the first start by the compiler that comes with PyTorch, and captured as CUDA graphs.

| Milliseconds for a long sentence (11 s of speech) | Upstream, default | Engine |
| --- | ---: | ---: |
| Features of the voice prompt, when it is new | 70 | 8 |
| Speech tokens (language model) | 4,673 | 104 |
| Mel spectrogram (flow decoder) | 314 | 47 |
| Waveform (vocoder) | 127 | 12 |

**Language model.** Speech tokens are made one after another, so what counts is the time of one pass through the 24 layers:
0.85 ms for a single request.

* A pass is a chain of 150 kernels that run for a few microseconds each. Most of that time goes into waiting for memory, so
  every kernel requests all of its data at the start. Several passes are submitted at once; sampling happens on the GPU, and
  no pass waits for the CPU.
* The weights are 10-bit integers with a common scale for every 64 of them, because reading the weights is the largest part
  of the work. Each weight takes one of the two integers next to it, chosen such that the errors in a product compensate for
  each other (`training/rounding.py`, after [GPTQ](https://arxiv.org/abs/2210.17323)). The predicted probabilities then
  differ from those in fp32 by a KL divergence of 0.6 to 4 · 10⁻⁵; requests with an instruction are at the upper end. With
  bf16, the format upstream uses with vLLM, it is 1.5 to 10 · 10⁻⁴.
* A small draft network guesses the next tokens, and one pass checks all guesses: 2.1 to 2.4 tokens per pass for a single
  request, 1.7 for 32 at a time. A guess counts only if it is the token that sampling picks anyway. The result is therefore
  the same, bit for bit, with and without guesses, and a bad draft network could only cost time.
* The tokens of a request do not depend on the other requests in the batch, also bit for bit.

**Flow decoder.** The same 10 steps, guidance and noise as upstream. The two branches of the guidance and all segments of a
batch are packed back to back, almost without padding, in a memory layout that matches the matrix units of the GPU. Whatever
depends only on the step is computed once at start-up. Matrix products are computed in fp16, in sums of 64 terms that are
added up in fp32; what the layers pass on is in fp32. The relative error of the mel spectrogram is 0.4 to 0.8 · 10⁻³, and up
to 1.7 · 10⁻³ if a single segment fills the largest batch.

**Vocoder.** Own kernels for the convolutions and activations. The pitch predictor computes with pairs of 32-bit numbers,
because the pitch is summed up over the whole segment, and its rounding errors with it. For the same mel spectrogram the
waveform agrees with upstream's to 81 dB or better.

**Voice prompt.** The speaker model and the speech tokenizer run on the GPU; upstream computes the speaker embedding on one
CPU thread. The features of the last 256 recordings are kept, so they are computed once per voice.

**Around them.** The segments of a long text are generated at the same time instead of one after another. MP3 and Opus come
from the encoders that ffmpeg uses, LAME and libopus, but inside the process, and Opus for long clips on several cores.
Recordings that libsndfile cannot read are decoded with FFmpeg's libraries, in a process of their own that is limited to 10
seconds and 2 GiB, because a damaged or malicious file can keep these libraries busy for minutes or make them crash. They do
not follow playlists, which could name any file of the host. The grammars for the normalisation of texts are applied by two
more processes: the library for it blocks the Python interpreter for up to 0.2 ms per character, and everybody else would
have to wait.

**One stream.** Everything runs on one GPU stream, and while a CUDA graph runs, the engine does nothing else on the GPU. An
earlier version moved the next weights into the cache of the GPU meanwhile, which made a pass a quarter faster, and analysed
voices on a second stream. That worked as long as it had the card to itself. As soon as other processes used the card, too,
it died of an "illegal memory access" after seconds or minutes. The cause must be in the driver (595.71) or below, because
PyTorch's own functions are enough to provoke it: `benchmarks/shared_gpu.py` starts 8 processes that multiply matrices next
to a graph, and 6 of them die within a minute; if the products follow the graph on the same stream, none does. The final
version was tested with five engines and another process on one card for ten minutes, and with 40 starts, four at a time,
without a failure.

## Differences from upstream

The same input gives the same distribution of speech. These are the exceptions:

* A text without punctuation is divided after 200 tokens at the latest. Upstream passes it to the model in one piece,
  however long it is. With a `speed` below 1, the limit is lower in proportion, so that slow speech does not get too long
  either: at 0.4 it is 80 tokens, and some ordinary sentences are divided as well.
* The speech of one segment ends after 82 seconds at the latest, that of upstream only after 20 speech tokens per text
  token.
* The model needs `<|endofprompt|>` in the prompt text, the instruction or the cross-lingual text. Where it is missing, the
  engine adds it together with the standard system prompt, and upstream reports an error.
* The model may not end the speech before it has 2 speech tokens per text token. Like upstream with vLLM, the engine rules
  out all tokens that end it until then; upstream's own loop rules out only one of them.
* Segments that [fail in the model](#failed-segments) are made again.
* Upstream normalises texts in another way if the package `ttsfrd` is installed. The engine does what it does without.
* Not supported: streaming, voice conversion, and other models than Fun-CosyVoice3-0.5B-2512.

## Development

| | |
| --- | --- |
| `cv3/engine.py` | scheduler: requests, batches, prompt cache |
| `cv3/lm.py`, `cv3/kernels/lm.cu` | language model with speculative decoding |
| `cv3/flow.py`, `cv3/kernels/dit.cu` | flow decoder |
| `cv3/vocoder.py`, `cv3/kernels/hift.cu` | vocoder |
| `cv3/prompt.py`, `cv3/decode.py` | features of the recording; decoding it, as a program of its own |
| `cv3/text.py`, `cv3/normalize.py` | normalisation, splitting and tokens of a text; applying the grammars, as a program of its own |
| `cv3/server.py`, `cv3/access.py`, `cv3/storage.py` | HTTP service; key and size limit; recordings by URL, stored results |
| `cv3/encode.py` | WAV, MP3 and Opus |
| `cv3/cuda.py`, `cv3/files.py` | compiling and launching kernels; files of the caches |
| `tests/` | every stage against upstream's unmodified code; the service, the caches, the encoder, the tables of the measurements |
| `benchmarks/` | speed, quality, failures and robustness against upstream; how many tokens to guess; the fault described under "One stream" |
| `training/` | makes the draft network and the rounding of the weights |
| `docs/ACCEPTANCE.md` | limits, written before the first result, and what happened to them since |
| `docs/results/` | the measurements behind the tables above |

Tests and benchmarks need a few more packages:

```bash
.venv/bin/pip install -r requirements-dev.txt -c constraints.txt
.venv/bin/python -m pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

Without further preparation, only those tests run that need neither the model nor upstream, such as the ones of the service;
the others are skipped. `tests/conftest.py` explains how to provide what they need.

`assets/` is not in git, but in the release, packed with the command below. Whoever changes it also has to renew the
checksums in `deploy/SHA256SUMS.assets` and `deploy/install.sh`.

```bash
tar --sort=name --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX --mtime='2026-12-25 00:00Z' --format=ustar \
    -cf cosyvoice3-assets.tar assets
```

The comparison with upstream is repeated like this. `benchmarks/*.py` explain their arguments, among them `--vllm` and
`--trt` for upstream's accelerated configurations, and `--neighbours` for a shared card.

```bash
python benchmarks/jobs.py FLEURS_DIR wmt24.jsonl jobs.jsonl
UPSTREAM_ENV/bin/python benchmarks/upstream.py speed CHECKOUT MODEL_DIR upstream.json --jobs jobs.jsonl --clients 4
UPSTREAM_ENV/bin/python benchmarks/upstream.py stages CHECKOUT MODEL_DIR stages_upstream.json
UPSTREAM_ENV/bin/python benchmarks/upstream.py speak CHECKOUT MODEL_DIR upstream/ --jobs jobs.jsonl
python benchmarks/stages.py MODEL_DIR CHECKOUT stages_engine.json
python benchmarks/service.py speed http://127.0.0.1:8001 CHECKOUT engine.json --jobs jobs.jsonl
python benchmarks/service.py load  http://127.0.0.1:8001 CHECKOUT load_new.json
python benchmarks/service.py load  http://127.0.0.1:8001 CHECKOUT load_known.json --known
python benchmarks/speedup.py upstream.json --engine engine.json --load load_new.json load_known.json
python benchmarks/service.py speak http://127.0.0.1:8001 engine/ --jobs jobs.jsonl
for part in asr speaker mos; do python benchmarks/score.py $part jobs.jsonl MODELS $part.json upstream engine; done
python benchmarks/report.py jobs.jsonl upstream engine asr.json speaker.json mos.json
python benchmarks/failures.py MODEL_DIR jobs.jsonl ID...
python benchmarks/robustness.py http://127.0.0.1:8001 CHECKOUT jobs.jsonl --seconds 900
```

## Licences

[NOTICE](NOTICE) lists the works this one builds on. Parts of the code follow CosyVoice, which is under the [Apache License
2.0](LICENSES/Apache-2.0.txt), like the model and the grammars.

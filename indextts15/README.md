# IndexTTS 1.5 inference engine

An inference engine for [IndexTTS-1.5](https://huggingface.co/IndexTeam/IndexTTS-1.5), a model that speaks Chinese and
English with the voice of a short recording, or with a blend of several voices. It takes the place of
[index-tts-vllm](https://github.com/Ksuriuri/index-tts-vllm), "upstream" in the following, with the same HTTP interface.

> **bilibili Index Inside.** The model is by bilibili Index, and two files of this engine are a secondary development based on
> it. Its licence permits non-commercial use; commercial use needs bilibili's written permission, see [Licences](#licences).

* **Speed:** 36 milliseconds for a sentence with 4 seconds of speech, 94 for one with 11, and 198 for a text with 52. That is
  9.3 to 12 times faster than upstream's release 1.0 for single sentences and 14 to 25 times for longer texts, and the
  service has 34 to 37 times the capacity of a server of upstream that works on one request at a time.
* **Quality:** the same networks, rules and random numbers as upstream; only the rounding of numbers differs. That is enough to
  lead most sentences on another way at some point, so both were compared: in 1,480 clips of each, recognition errors, similarity
  of the voice, predicted naturalness and duration stayed within limits that had been set beforehand, for Chinese, for English,
  and for voice fusion. No person has judged the clips yet.
* **Memory:** 4.9 GiB of GPU memory, and 5.0 with unusually long recordings. Upstream 1.0 took 6.2 on the same card and should
  take 4.8 on one with 24 GB, because vLLM is given a share of the card.

Everything was measured on one type of computer: an RTX 4090 (a version with 48 GB, of which the engine uses 5),
driver 595.71, ten cores of a Xeon Gold 6530, Ubuntu 22.04. WSL2 has not been tested. The kernels are made for the 128
SMs of this card; with fewer of them, for example on an RTX 4090 D, the engine refuses to start.

## Quick start

Needs Linux (x86-64), an RTX 4090 with 5.2 GiB of free memory, a driver for CUDA 12.8 or newer, and Python 3.11 or 3.12 with
its module `venv`: `sudo apt install python3.11 python3.11-venv` on Ubuntu 22.04, `sudo apt install python3.12-venv` on 24.04.
The installation takes 10 GB of disk space, and pip's cache 4 GB more until `.venv/bin/pip cache purge`.

```bash
git clone https://github.com/KevinWang676/ultrafast-tts-engine.git
cd ultrafast-tts-engine/indextts15
deploy/install.sh                                  # Python environment, model and other files: downloads 6 GB
(umask 077; openssl rand -hex 32 > api_key)        # a key that clients have to know
VOICE_SERVICE_API_KEY_FILE=api_key deploy/run.sh   # serves on port 8010 until Ctrl+C; restarts after a failure
```

The service answers about 11 seconds after the start, and after a minute or more the first time, when it compiles its kernels
and grammars. In a second terminal, in the same directory:

```bash
curl -f -o out.wav -H "Authorization: Bearer $(cat api_key)" -H 'Content-Type: application/json' \
     -d '{"text": "Hello! This is a first test.", "audio_paths": ["/path/to/voice.wav"]}' http://127.0.0.1:8010/tts_url
```

Only use voices of people who have agreed to it. If something is wrong with a request, the answer has the reason; without
`-f -o out.wav`, curl shows it.

The installer only downloads what is missing, continues where it was interrupted, and compares every file with the version
that was tested. If you have the model already, for example for upstream, name its directory: `deploy/install.sh MODEL_DIR`,
and set `INDEXTTS_MODEL_DIR` to it for the service. Without a system-wide Python: `conda create -y -p .python python=3.11`,
then `PYTHON=.python/bin/python deploy/install.sh`. Mirrors: `HF_ENDPOINT` for Hugging Face, `PIP_INDEX_URL` for PyPI,
`RELEASE_URL` for the release of this repository, which has the draft network and the rounding of the weights.

### In place of upstream

The service understands the requests, the routes and the command line of upstream's `api_server.py`. On a computer where
upstream runs already, install it with the model that is there, and with upstream's versions of the packages that read
numbers, dates and abbreviations, so that texts are read as before:

```bash
UPSTREAM_PYTHON=/path/to/python/of/upstream deploy/install.sh /path/to/IndexTTS-1.5
INDEXTTS_MODEL_DIR=/path/to/IndexTTS-1.5 VOICE_SERVICE_API_KEY_FILE=api_key deploy/run.sh --port 8011
```

Nothing of upstream is changed by that, and later runs of `install.sh` keep to these versions. If the card has room for both,
the two services can run next to each other. Three things are stricter than in upstream's own server: every route except
`/health` needs a key in the header `Authorization`, only programs on the same computer reach the service unless
`--host 0.0.0.0` is given, and there are [limits](#settings).

## HTTP interface

| Route | Body (JSON) | |
| --- | --- | --- |
| `POST /tts_url` | `text`, `audio_paths` (list of paths or URLs), optional `seed` (default 8) | speaks `text` like the recording, or with the blend of the voices of several recordings |
| `POST /tts` | `text`, `character` | the same with the name of a voice from `speaker.json`, see `INDEXTTS_SPEAKERS` |
| `POST /audio/speech` | `input`, `voice`, `model` (required, but ignored) | the same in the style of OpenAI, always WAV |
| `GET /audio/voices` | | the content of `speaker.json` |
| `GET /health` | | 200 as long as the engine works, otherwise 503; the only route that needs no key |
| `GET /metrics` | | counters in the text format of Prometheus |

`/tts_url` and `/tts` also take `response_format`: `wav` (default; 24 kHz, 16 bits, mono) or `opus` (Ogg, 32 kbit/s, with
the header `X-Voice-Transport-Format: opus`).

**Voice fusion** averages what the networks know of the voices, exactly as upstream does it: a recording that is named
twice counts twice. Up to 16 recordings.

**Seeds.** The same request with the same seed gives the same speech, whatever else the service is doing. With
`"seed": null`, or on the routes that take the name of a voice, every answer is another one.

Recordings can have any format that FFmpeg reads, at least 43 ms, at most 106 s and up to 25 MB; 3 to 10 seconds are enough. All
channels together can have 67 million samples, which eight of them reach at 96 kHz after 87 seconds. A relative path counts from
the directory of the engine. A recording that was loaded from a URL is used again for up to an hour, also if there is another
file at this URL by then. Texts have up to 5,000 characters.

| Status | Meaning |
| --- | --- |
| 200 | The audio file |
| 401 | The header `Authorization: Bearer KEY` is missing or wrong |
| 413 | The body is too large, more than about 1 MB |
| 500 | As in upstream: this request cannot succeed, for example because the recording is unusable. The body is `{"status": "error", "error": "..."}` with the reason |
| 503 | Another attempt may succeed: overload, a time limit, a server that did not send the recording, a failure of the GPU, too little memory, a shutdown, or no key configured |

What is refused before the service looks at the body, because of its key, its size, its route or because there are too many
requests, gets `{"detail": "..."}` instead.

**Security.** By default, only programs on the same computer can reach the service. `--host 0.0.0.0` opens it for others;
as it speaks plain HTTP, put a proxy with TLS in front of it then. It reads any path and downloads any URL that a request
names, also from the internal network of its host, and it follows wherever the server behind a URL sends it. So give the key only
to applications that you trust with that. What such a server sends can do little harm: it is 25 MB at most, within a minute, and
nothing that would have to be decompressed, and other requests go on, however it comes. Only load model files that the installer
has checked: PyTorch before 2.10 has [a flaw](https://github.com/advisories/GHSA-63cw-57p8-fm3p) that lets a manipulated file run
code. Requests to the service cannot make use of it, because model files are only loaded at the start.

## Settings

Environment variables. `--host`, `--port` and `--model_dir` on the command line take precedence;
`--gpu_memory_utilization` is accepted and ignored. Relative paths count from the directory of the engine.

| Variable | Default | |
| --- | --- | --- |
| `VOICE_SERVICE_API_KEY`, `VOICE_SERVICE_API_KEY_FILE` | | the key, or a file that contains it; the file may change while the service runs |
| `INDEXTTS_HTTP_HOST`, `INDEXTTS_HTTP_PORT` | `127.0.0.1`, `8010` | with `0.0.0.0`, other computers can reach it, too |
| `INDEXTTS_MODEL_DIR` | `models/IndexTTS-1.5` | published model |
| `INDEXTTS_ASSETS_DIR` | `assets` | draft network and rounding of the weights |
| `INDEXTTS_SPEAKERS` | | a file like upstream's `assets/speaker.json`, for the routes that take the name of a voice |
| `INDEXTTS_RULES` | `1.0` | the version of upstream whose results are reproduced: its release `1.0` or its branch `master`, which needs 0.4 GiB more GPU memory; [see below](#differences-from-upstream) |
| `INDEXTTS_HTTP_MAX_CONCURRENCY` | 16 | requests in the engine at the same time |
| `INDEXTTS_HTTP_MAX_PENDING` | 64 | requests waiting for that or for their recordings; more get 503 at once |
| `INDEXTTS_HTTP_QUEUE_WAIT_SECONDS`, `INDEXTTS_HTTP_TIMEOUT_SECONDS` | 120, 120 | longest wait, longest synthesis; then 503 |
| `INDEXTTS_TEXT_MAX_CHARS` | 5000 | longer texts are refused |
| `INDEXTTS_REFERENCE_MAX_BYTES`, `INDEXTTS_REFERENCES_MAX` | 25 MiB, 16 | size of a recording (1 to 64 MiB), recordings per request |
| `INDEXTTS_OPUS_BITRATE` | `32k` | `INDEX_TTS_TRANSPORT_OPUS_BITRATE` works, too |
| `INDEXTTS_GPU_MEMORY_LIMIT_GB` | 8 | in GiB; the process never takes more from PyTorch's allocator |
| `INDEXTTS_STALL_SECONDS` | 30 | no progress for so long counts as a hang |
| `INDEXTTS_CACHE_DIR` | `~/.cache/indextts-engine` | compiled kernels and grammars |
| `INDEXTTS_PYTHON` | `.venv/bin/python` | interpreter used by `run.sh` |

## Operation

* If the GPU reports an error, or if there is no progress for `INDEXTTS_STALL_SECONDS` although there is something to do, the
  process ends, and `run.sh` starts a new one after 3 seconds. Only settings with invalid values end `run.sh` as well.
* The log has one line for every synthesis, with the time spent in each stage, and one for every request that fails, with
  the reason. Neither contains texts or URLs; of a recording that cannot be loaded, the path or the name of the server is there.
  `/metrics` counts the answers to all POST requests by status, also to those that were refused because of their key or their size
  and are not in the log.
* The process takes 4.9 GiB of GPU memory from the start on (5.3 with the rules of `master`), so that it does not have to ask
  the driver for more while it works. With a recording of 60 seconds it was 5.0; most of what is beyond the usual is given back
  after five idle seconds ([measurements](docs/results/memory.txt)).
* It also needs 1.2 GiB of RAM after the start, and up to 1.9 in the endurance tests, because the service keeps up to 0.25 GiB
  of recordings from URLs, and the C library some of what has been given back ([details](docs/results/details.txt), 22). The
  samples of a new recording come on top until it has been analysed: 22 MiB for a minute in stereo at 48 kHz, and never more
  than 256 MiB. With the Python 3.11.0rc1 of Ubuntu 22.04, requests with large recordings that fail can take another 0.35 GiB
  for a moment ([details](docs/results/details.txt), 16).
* If other processes fill the card, requests with new voices or unusually long recordings can fail with 503; the service
  recovers by itself as soon as there is memory again. In the same situation, upstream's language model stopped for good, which
  its `/health` does not notice ([details](docs/results/details.txt)).
* After a pause, a request takes a little longer: a short sentence as Opus 45 ms instead of 42 after one second, and 56
  after 30. By then the card has lowered its clocks; it does so when it has had nothing to do for 15 to 18 seconds
  ([details](docs/results/details.txt), 20).
* WSL2 should work, but has not been tested. The engine only uses documented CUDA functions and hands every launch over to
  the driver at once, but all timings here come from Linux without a hypervisor in between. The driver for Windows lowers the
  clocks sooner, even between short bursts of work, which has made a language model [about 15 times
  slower](https://github.com/unslothai/llama.cpp/pull/610) under WSL2. If `nvidia-smi` shows less than 10251 MHz for the memory
  while the engine speaks, an administrator can lock the clocks on the side of Windows. `nvidia-smi -lmc 10251` and
  `nvidia-smi -lgc 2520` should give those of the measurements here, and `-rmc` and `-rgc` undo it. With these clocks, the card
  takes 65 watts without any work, instead of 24.

## Results

### Speed

Time of the whole HTTP exchange for a WAV file, one request at a time, on an otherwise idle card: the median for twelve
recordings, with the same texts and seeds for all systems. Every system was measured twice, and of the two runs the faster one
counts for each cell, because other programs on the same computer can only make it slower. In brackets, how many times faster the
engine is than upstream's release 1.0 and than its newer branch `master`, for every second of speech. A new voice is one that the
engine has not met before; upstream analyses the recordings anew for every request. Upstream's own server knows neither Opus nor a
limit for the number of requests at a time; both were added for these measurements
([upstream_server.py](benchmarks/upstream_server.py)).

| Text, length of the speech | Upstream 1.0 | Upstream `master` | Engine, new voice | Engine, known voice |
| --- | ---: | ---: | ---: | ---: |
| Short sentence, Chinese, 4 s | 394 ms | 319 ms | 36 ms (10.1x, 8.0x) | 33 ms (11.8x, 9.3x) |
| Short sentence, English, 4 s | 407 ms | 345 ms | 42 ms (9.3x, 7.7x) | 37 ms (10.6x, 8.8x) |
| Long sentence, Chinese, 11 s | 885 ms | 656 ms | 94 ms (9.8x, 7.2x) | 84 ms (10.4x, 7.6x) |
| Long sentence, English, 11 s | 875 ms | 669 ms | 93 ms (9.9x, 7.5x) | 87 ms (10.3x, 7.8x) |
| Fusion of 2 voices, Chinese, 11 s | 942 ms | 706 ms | 89 ms (10.0x, 7.2x) | 87 ms (10.8x, 7.9x) |
| Fusion of 2 voices, English, 12 s | 951 ms | 748 ms | 98 ms (9.9x, 7.3x) | 90 ms (10.4x, 7.7x) |
| Fusion of 5 voices, Chinese, 11 s | 1,044 ms | 799 ms | 104 ms (9.6x, 7.4x) | 91 ms (11.3x, 8.7x) |
| Three sentences, Chinese, 25 s | 1,990 ms | 1,411 ms | 123 ms (16.3x, 12.2x) | 118 ms (16.9x, 12.6x) |
| Paragraph, Chinese, 52 s | 4,045 ms | 2,982 ms | 198 ms (20.8x, 15.1x) | 199 ms (21.2x, 15.4x) |
| Paragraph, English, 46 s | 3,307 ms | 2,472 ms | 242 ms (13.9x, 9.9x) | 235 ms (14.2x, 10.1x) |
| 500 characters, Chinese, 112 s | 8,430 ms | 6,085 ms | 344 ms (24.9x, 17.8x) | 340 ms (25.2x, 18.0x) |

* **Single sentences are 9.3 to 12 times faster than with release 1.0, not 20 times,** and 7 to 9 times faster than with `master`.
  About half of the engine's time is what the card needs just to read the weights of the language model from its memory, see
  [below](#how-it-works).
* **Texts of several sentences** gain more, because upstream says them one after another and the engine all at once: 14 to 17
  times for three sentences and for the paragraph in English, 21 to 25 times for the longer texts in Chinese. The English one
  gains less, because upstream's rules divide it into just two pieces, and the Chinese one of about the same length into six.
* **Opus** instead of WAV adds 8 to 21 ms for a sentence, 31 to 34 ms for 52 seconds of speech and 92 to 112 ms for 112 seconds;
  with upstream, for which ffmpeg does it, 120 to 340 ms for a sentence and up to 2,400 for the longest text. With Opus, the
  engine is 11 to 13 times faster than release 1.0 for single sentences and 16 to 24 times for longer texts ([all
  tables](docs/results/speed_tables.md)).
* **Compressed recordings.** The recordings of these measurements are WAV files. If a new voice comes as MP3, M4A, WebM or Ogg,
  its first request takes 10 to 16 ms longer, and one with a blend of two new voices 17 to 29, because FFmpeg has to decode
  them. That is still 7 to 10 times faster than with release 1.0 ([details](docs/results/details.txt), 18).

Several clients, each of which sends the next request as soon as it has the answer to the last one; Opus, the texts of the first
four rows; requests per second:

| Clients | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine, new voices | 13.0 | 20.7 | 30.4 | 39.2 | 42.7 | 42.5 |
| Engine, known voices | 13.5 | 21.8 | 32.5 | 42.6 | 46.1 | 46.2 |
| Upstream 1.0, one at a time | 1.22 | – | 1.25 | – | – | – |
| Upstream 1.0, up to 16 at a time | 1.23 | 1.71 | 2.09 | 2.46 | 2.75 | 2.72 |
| Upstream `master`, up to 16 at a time | 1.40 | 2.27 | 2.80 | 2.93 | 3.22 | 3.26 |

A server of upstream that works on one request at a time manages 1.25 of these requests per second. The engine has 34 to 37 times
that capacity, 16 to 17 times that of release 1.0 with up to 16 requests at a time, and 13 to 14 times that of `master` with 16.

The numbers behind this are in [speed_engine.txt](docs/results/speed_engine.txt) and
[speed_upstream.txt](docs/results/speed_upstream.txt).

### Quality

With the same input, every stage gives the same result as upstream's own code, up to rounding
([docs/results/equivalence.txt](docs/results/equivalence.txt)):

| | Engine | For comparison |
| --- | --- | --- |
| Text normalisation, sentences, tokens of the text | identical for 1,311 texts, and for 38,591 random ones ([text.txt](docs/results/text.txt)) | |
| What the networks make of a voice, relative error | at most -60 dB | |
| Another token of speech than in exact arithmetic (fp32), with the same random number | 0.8 % of the tokens ([details](docs/results/details.txt)) | 0.5 % in upstream 1.0 |
| Latent vectors of whole sentences, relative error, three sentences | -61.6 to -62.4 dB | |
| Waveform for the same latent vectors, relative error, 60 sentences of up to 343 tokens | median -55.8 dB, worst -43.8 dB | median -52.0 dB, worst -37.5 dB in upstream |
| Sentences for which both draw the same tokens | spectra differ by 0.01 dB | |

A single token that ends differently leads a sentence on another way, so most sentences are not the same in both. Whether they
are equally good was judged by six other models.

1,480 clips of upstream 1.0 were compared with 1,480 of the engine: 740 texts from FLEURS and WMT24, Chinese and English, from
a few words to several sentences, each of them twice. 440 are spoken with the voice of one recording, 220 with a blend of two
to five, and 80 with the voice of a speaker of the other language. The 100 recordings, also from FLEURS, had not been used for
the draft network or for the rounding of the weights. Both systems got the same requests with the same seeds. The limits had
been [written down](docs/ACCEPTANCE.md) before any speech was scored.

| | Upstream | Engine | All | Chinese | English | Voice fusion | Limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Characters or words recognised wrongly | 1.80 % | 1.87 % | +0.07 [-0.06, +0.18] | +0.06 [-0.05, +0.17] | +0.07 [-0.21, +0.30] | -0.04 [-0.43, +0.24] | ≤ +0.5 points |
| Similarity to the voice | 0.683 | 0.683 | -0.000 [-0.002, +0.001] | +0.001 [-0.001, +0.002] | -0.002 [-0.004, +0.000] | +0.001 [-0.002, +0.003] | ≥ -0.01 |
| Naturalness, DNSMOS P.835 | 2.923 | 2.917 | -0.006 [-0.012, -0.000] | -0.004 [-0.010, +0.002] | -0.008 [-0.017, +0.001] | -0.009 [-0.019, +0.001] | ≥ -0.05 |
| Naturalness, DNSMOS P.808 | 3.631 | 3.622 | -0.008 [-0.014, -0.002] | -0.007 [-0.015, +0.000] | -0.009 [-0.019, -0.000] | -0.013 [-0.024, -0.001] | ≥ -0.05 |
| Naturalness, UTMOS | 3.360 | 3.355 | -0.005 [-0.015, +0.005] | -0.003 [-0.014, +0.008] | -0.007 [-0.024, +0.009] | -0.009 [-0.028, +0.010] | ≥ -0.05 |
| Duration | 10.25 s | 10.26 s | 1.001 [0.998, 1.004] | 1.001 [0.997, 1.005] | 1.001 [0.996, 1.006] | 1.005 [0.998, 1.012] | 0.97 ... 1.03 times |

The last four columns before the limits show the difference between the engine and upstream, with 95 % intervals. Words were
recognised by Paraformer and Whisper, voices compared by ERes2NetV2, and naturalness predicted by three networks that were
trained with the judgements of listeners. No clip of either system was mute, in none was more than half of the text wrong, and
none went on without an end: the longest one was 1.5 times as long as the median of the clips of its text, in both.
[docs/results/quality.txt](docs/results/quality.txt) has smaller groups as well; those are too small to decide anything.

All differences of naturalness are far within their limits, but most of them have the same sign. To find out whether they are
real, both systems spoke all 740 texts in four more rounds with other seeds, and a slow program in plain PyTorch spoke them five
times with exact arithmetic (fp32, the published weights without rounding). Difference in all rounds together, with 95 % intervals
([docs/results/quality_rounds.txt](docs/results/quality_rounds.txt)):

| | Engine and upstream | Exact arithmetic and upstream |
| --- | ---: | ---: |
| Naturalness, DNSMOS P.835 | -0.003 [-0.006, -0.000] | -0.000 [-0.003, +0.002] |
| Naturalness, DNSMOS P.808 | -0.006 [-0.009, -0.002] | -0.002 [-0.004, +0.001] |
| Naturalness, UTMOS | -0.003 [-0.009, +0.003] | -0.004 [-0.008, +0.001] |
| Duration | 1.000 [0.998, 1.002] | 1.000 [0.999, 1.002] |

So the one in P.808 is real, and the one in P.835 probably, too. They come from the rounding of numbers, mostly to 8 bits, that
makes the engine fast, because exact arithmetic is as good as upstream. They are tiny: 0.006 and 0.003 on a scale from 1 to 5, an
eighth of the limit and less. Two rounds of upstream alone, with nothing but other seeds, differ by up to 0.013. Where both
systems drew the same tokens, in 780 of the 2,960 pairs of the extra rounds, P.808 differs by -0.002 [-0.003, +0.000], in the
other pairs by -0.006 [-0.011, +0.000].

All of this comes from programs; no person has judged the clips yet.

### Robustness

`benchmarks/robustness.py` attacks the running service.

* **Unusable input.** 71 checks with broken recordings, dead and malicious URLs, odd texts and impossible parameters: every
  request gets an error with the reason, or speech of sensible length. A file that takes minutes to decode is given up after 10
  seconds, and does not slow down anybody else; while a server sends a recording one byte at a time, a short sentence takes 114
  ms instead of 55 ([log](docs/results/robustness_invalid.txt)).
* **Overload.** Of 240 requests at once, with room for 80, 80 were served, and 160 were refused with 503 within 0.21 seconds.
* **Clients that hang up.** 120 of them, after 0.02 to 0.62 seconds, left nothing behind.
* **Sustained use.** 12 clients that mix new and known voices, WAV files and compressed ones, paths and signed URLs, blends,
  short and long texts, broken recordings, and requests that they abandon: 52,911 requests in half an hour on a quiet card, and
  4,093 in ten minutes next to three other programs that kept it busy. The repeated ones got the same answer every time, bit for
  bit. GPU memory did not grow, RAM rose by 3 % within the half hour, more slowly towards its end, and a short request took as
  long afterwards as before ([quiet](docs/results/robustness_quiet.txt), [busy](docs/results/robustness_neighbours.txt)). The
  same with the rules of `master`, 14,015 requests within eight minutes ([log](docs/results/robustness_master.txt)).
* **Clips that are too short** are rare, but the model makes them: of 64,507 clips in this half hour and in an earlier one with
  other requests, one had 0.4 seconds, nearly mute, instead of five. Upstream makes the same clip of the same request
  ([details](docs/results/details.txt), 17), and like upstream, the engine passes it on. An application can compare the length of
  the speech with that of the text, and ask once more with another seed.
* **A nearly full card.** With 5.1 GiB free, 62 clips of the quality evaluation were the same bit for bit, and new recordings of
  up to 100 seconds worked. With 4.9 GiB, the service started and said the 62 clips right, too, but new recordings of 60 and 100
  seconds were refused with 503 and the reason, while everything else went on. With 4.7 GiB it does not start, and says why
  ([log](docs/results/memory.txt)).
* **Rare orders of events.** The scheduler was also run on a simulated GPU, where at any line another thread may go on: no error
  in 4,602 runs with 170,274 requests, although clients hang up, memory runs out and the GPU fails
  ([details](docs/ACCEPTANCE.md#the-scheduler-on-a-simulated-gpu)).
* **Memory.** NVIDIA's compute-sanitizer finds no access outside of an allocation
  ([details](docs/ACCEPTANCE.md#memory-and-synchronisation)).

### Open points

* **WSL2** has not been tested, see [Operation](#operation).
* **No person has judged the clips** yet.
* **The licence of the model** for commercial use, see [Licences](#licences).

## How it works

One process, one GPU stream, no inference framework. The networks run mostly in kernels written for this model
(`itts/kernels`), compiled at the first start by the compiler that comes with PyTorch.

| Milliseconds for every second of speech | Upstream 1.0 | Engine |
| --- | ---: | ---: |
| Text, recordings, and what the language model has to know of the voice | 4.7 | 0.4 |
| Tokens of speech | 66.0 | 6.5 |
| Latent vectors and vocoder | 8.5 | 1.1 |
| Together | 79.1 | 8.1 |

Two long sentences, each with twelve new voices, one at a time; upstream inside its own process, the engine from the log of its
service, without the encoding of the file.

**Tokens of speech.** A language model with 24 layers and 480 million weights says one token after another, 23 per second
of speech. This is where four fifths of the time go, so what counts is the time of a pass through its layers: 0.55 ms, and 0.66
with the choice of the tokens and the next guesses ([details](docs/results/details.txt)).

* All 128 SMs stay in a single kernel for 4 or 8 passes. Each of them has its own share of every matrix, always the same, so
  that it can request the weights of the next layers in time, and they pass results on through the L2 cache. Reading the
  weights, 501 MB, at the full speed of the memory takes 0.50 of the 0.55 ms: this part cannot get much faster on this card.
* The weights are 8-bit integers with a common scale for every 64 of them. Each one takes an integer next to it, chosen
  such that the errors in a product compensate for each other (`training/rounding.py`, after
  [GPTQ](https://arxiv.org/abs/2210.17323)). The keys and values of earlier tokens have 8 bits, too. The predicted
  probabilities then differ from those in fp32 by a KL divergence of 3 to 5 · 10⁻⁵ per token, and neither their entropy nor
  the ends of sentences are shifted noticeably ([docs/results/rounding.txt](docs/results/rounding.txt)); with the nearest
  integers it would be 9 to 14 · 10⁻⁵.
* A small draft network guesses the next tokens, and one pass checks up to 15 guesses, arranged as a tree: 2.4 to 2.6
  tokens per pass for a single sentence. A guess counts only if it is the token that sampling picks anyway, with the same
  random numbers that upstream would use. The result is therefore the same, bit for bit, with and without guesses, and a bad
  draft network could only cost time.
* Up to 12 sentences run at the same time, those of a long text as well, which upstream says one after another. The tokens
  of a sentence do not depend on the others, also bit for bit. As soon as there are several, a launch only has 4 passes, and
  the next one is submitted when 2 of them are left: what has to be done for a sentence that has just arrived or ended comes
  first. This gives 3 to 7 % more throughput with 2 to 8 clients, and takes 2 to 3 % off the time for long texts
  ([docs/results/schedule.txt](docs/results/schedule.txt)).

**Latent vectors.** As in upstream, the finished tokens pass through the same model once more, this time all at once; the
vocoder needs what comes out of its last layer. This pass, and the one for the prompt, use 10 bits per weight (KL divergence
3 · 10⁻⁶) and keys and values in fp16.

**Vocoder (BigVGAN).** Own kernels for the convolutions and for the activations, which upstream's kernels compute with
twice the sampling rate, captured as CUDA graphs. For the same latent vectors, the waveform differs from one in exact
arithmetic by -55.8 dB in the median of 60 sentences and by -43.8 dB at worst; upstream's by -52.0 and -37.5 dB
([docs/results/vocoder.txt](docs/results/vocoder.txt)).

**Voices.** The networks that analyse a recording are small, but in PyTorch they have more than 500 operations, and submitting
these one by one kept the CPU busy for longer than the GPU needs to compute them. Here a kernel does a matrix product in fp32
together with everything around it: 5 seconds of speech take 2.0 ms, 20 seconds 4.7 ms. What is known of the last 256 voices
is kept.

**Around them.** Texts are normalised with the same transducers as in upstream (WeTextProcessing), but by code that only
follows the paths a text can take and remembers them; if it ever disagrees with the library for one of its test sentences,
the library is used. Opus is encoded by libopus with the settings of `ffmpeg -application voip -vbr on`, inside the process and on
several cores. WAV, AIFF and FLAC files are read by libsndfile. All others are decoded with FFmpeg's libraries, every one in a
process of its own that is limited to 10 seconds and 2 GiB, because a damaged or malicious file can keep these libraries busy for
minutes or make them crash. From the first of these recordings on, five such processes wait for the next ones.

**One stream.** Everything runs on one GPU stream, and while a CUDA graph runs, the engine does nothing else on the GPU:
with the driver used here, a process that does can die of an "illegal memory access" when other processes use the card, too
([details](docs/results/details.txt)).

## Differences from upstream

The same input gives the same distribution of speech, up to rounding. These are the exceptions:

* **Versions.** Upstream's release 1.0 marks the end of the text in the prompt of the language model, numbers the positions
  of the speech from 2, and lets the repetition penalty hit the first token numbers; its branch `master` does not. This
  engine does what 1.0 does unless `INDEXTTS_RULES=master` is set. Which one a server runs can be told from its version of
  vLLM: 0.9 for 1.0, 0.16 for `master`.
* **Texts that upstream cannot read.** A sentence of more than 120 tokens with both commas and hyphens, but none where it
  could be divided, and a text that was cut in the middle of an emoji get an error from upstream. Here they are spoken.
* **Limits.** Texts beyond 5,000 characters, more than 16 recordings and recordings beyond 25 MB are refused.
* **Errors.** The messages are others than in upstream, where they are tracebacks. What another attempt can solve gets the
  status 503 instead of 500.
* Not supported: IndexTTS 1.0 and 2, streaming, and the web page.

## Development

| | |
| --- | --- |
| `itts/engine.py` | scheduler: requests, sentences, voices |
| `itts/lm.py`, `itts/kernels/lm*.cu, lm*.h` | language model: tokens of speech, with the draft network |
| `itts/rows.py` | the same model for prompts and latent vectors |
| `itts/draft.py`, `itts/rounding.py` | the two files in `assets/` |
| `itts/vocoder.py`, `itts/kernels/bigvgan.cu` | vocoder |
| `itts/voice.py`, `itts/kernels/voice.cu` | analysis of a recording |
| `itts/audio.py`, `itts/decode.py` | decoding a recording, partly in a program of its own |
| `itts/text.py` | normalisation, sentences and tokens of a text |
| `itts/server.py`, `itts/access.py`, `itts/download.py` | HTTP service; key and size limits; recordings by URL |
| `itts/encode.py` | WAV and Opus |
| `itts/cuda.py`, `itts/files.py` | compiling and launching kernels; files of the caches |
| `tests/` | every stage against upstream's unmodified code or exact arithmetic; the scheduler, also on a simulated GPU; the service, the encoder |
| `benchmarks/` | speed, quality and robustness against upstream |
| `training/` | makes the draft network and the rounding of the weights |
| `docs/ACCEPTANCE.md` | limits, written before any speech was scored, what came out, and all defects that were found |
| `docs/results/` | the measurements behind the tables above; those behind single numbers are in `details.txt` |

After `deploy/install.sh`, tests and benchmarks need three more packages:

```bash
.venv/bin/pip install -r requirements-dev.txt -c .venv/constraints.txt
.venv/bin/python -m pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

Tests that need something that is not there are skipped: the model, if it is neither in `models/IndexTTS-1.5` nor in the directory
that `INDEXTTS_MODEL_DIR` names, and what is needed for the comparison with upstream, see `tests/conftest.py`. The tests of the
service and those of the scheduler on a simulated GPU need neither. Two of the tests can go on for longer, always with new cases:

```bash
.venv/bin/python -m tests.simulation 60 1000       # the scheduler with random orders of events: seconds, first seed
.venv/bin/python -m tests.random_texts 60 1000     # random texts, against upstream's text front end
```

The comparison with upstream is repeated like this; the programs explain their arguments. `python` is the one of `.venv`, but
`score.py` needs an environment and models of its own, which it describes. ONE is a checkout of upstream's release, the tag
`IndexTTS-vLLM-1.0`, and ONE_ENV its Python environment. MASTER is one of the branch `master`: only that has the recordings.

```bash
export VOICE_SERVICE_API_KEY=$(cat api_key)        # what the benchmarks send
export OMP_NUM_THREADS=8                           # one for every core would slow upstream down in a container with a CPU limit
python benchmarks/upstream_server.py ONE/api_server.py ONE/api_server_app.py
(cd ONE && VLLM_USE_V1=0 ONE_ENV/bin/python api_server_app.py --model_dir MODEL_DIR --port 8101 --gpu_memory_utilization 0.06) &
until curl -sf http://127.0.0.1:8101/health; do sleep 1; done    # some minutes the first time, when it compiles an extension
python benchmarks/service.py speed http://127.0.0.1:8101 upstream.json --media MASTER --voices new
python benchmarks/service.py load http://127.0.0.1:8101 upstream_load.json --media MASTER --clients 1,4 --seconds 20
python benchmarks/service.py speed http://127.0.0.1:8010 engine.json --media MASTER
python benchmarks/service.py load http://127.0.0.1:8010 load.json --media MASTER --voices new,known --clients 1,2,4,8,16,32 --seconds 10
python benchmarks/speedup.py --engine engine.json load.json --upstream 1.0=upstream.json,upstream_load.json
python benchmarks/jobs.py --help                   # 740 texts and voices for the comparison of the quality: jobs.jsonl, MEDIA
python benchmarks/service.py speak http://127.0.0.1:8101 upstream/ --jobs jobs.jsonl --media MEDIA --rounds 0,1
python benchmarks/service.py speak http://127.0.0.1:8010 engine/ --jobs jobs.jsonl --media MEDIA --rounds 0,1
for part in asr speaker mos; do python benchmarks/score.py $part jobs.jsonl MODELS $part.json upstream engine --media MEDIA; done
python benchmarks/report.py jobs.jsonl upstream engine asr.json speaker.json mos.json
python benchmarks/robustness.py http://127.0.0.1:8010 jobs.jsonl --media MASTER --jobs-media MEDIA --pid PID --seconds 600
```

`assets/` is made like this, on one GPU with 24 GB. RECORDINGS has a directory for every speaker, TEXTS a text per line:

```bash
python training/voices.py MODEL_DIR RECORDINGS voices.pt
python training/corpus.py MODEL_DIR TEXTS voices.pt train corpus.pt
python training/corpus.py MODEL_DIR OTHER_TEXTS voices.pt dev check.pt
python training/rounding.py MODEL_DIR voices.pt corpus.pt assets/rounding.pt --check check.pt
python training/draft.py train MODEL_DIR voices.pt corpus.pt net.pt --check check.pt
python training/draft.py calibrate MODEL_DIR voices.pt corpus.pt net.pt assets/draft.pt
(cd assets && sha256sum draft.pt rounding.pt) > deploy/SHA256SUMS.assets
```

## Licences

[NOTICE](NOTICE) lists the works this one builds on. Parts of the code follow index-tts-vllm, which is under the [Apache
License 2.0](LICENSES/Apache-2.0.txt), and BigVGAN, which it contains, under the [MIT License](LICENSES/BigVGAN-MIT.txt).

The model has a licence of its own, the [bilibili Index-TTS model
licence](https://github.com/Ksuriuri/index-tts-vllm/blob/master/INDEX_MODEL_LICENSE), a copy of which is in
[LICENSES](LICENSES/INDEX_MODEL_LICENSE). It is free for non-commercial use. For commercial use, it asks for registration with
bilibili and for written permission beforehand. The page of the model on Hugging Face says "apache-2.0" instead. Whoever uses it
commercially, with this engine or with upstream's, should clear this up with bilibili.

This licence also applies to the two files in `assets/`, which the installer takes from the release of this repository. They are
a secondary development based on the bilibili Index-TTS model:

* `draft.pt`, a small network that guesses the next tokens. Its embeddings and its last matrix began as those of the model's
  language model, and it was trained on speech that the model had generated.
* `rounding.pt`, the language model with weights of 8 bits. It says for each published weight which integer near it is taken, and
  cannot be used without the published model.

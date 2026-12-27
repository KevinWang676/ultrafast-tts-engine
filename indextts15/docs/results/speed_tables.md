# All tables of the speed

Made from [speed_engine.txt](speed_engine.txt) and [speed_upstream.txt](speed_upstream.txt); the README explains how it was
measured. In brackets: how many times faster than upstream's release 1.0 and than its branch `master`, for every second of speech.

## One request at a time, WAV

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

## One request at a time, Opus

| Text, length of the speech | Upstream 1.0 | Upstream `master` | Engine, new voice | Engine, known voice |
| --- | ---: | ---: | ---: | ---: |
| Short sentence, Chinese, 4 s | 526 ms | 444 ms | 46 ms (11.1x, 8.8x) | 43 ms (12.8x, 10.1x) |
| Short sentence, English, 5 s | 564 ms | 497 ms | 50 ms (11.6x, 9.5x) | 46 ms (12.5x, 10.2x) |
| Long sentence, Chinese, 12 s | 1,162 ms | 869 ms | 112 ms (11.2x, 8.6x) | 100 ms (11.7x, 9.0x) |
| Long sentence, English, 11 s | 1,150 ms | 899 ms | 104 ms (10.7x, 8.6x) | 100 ms (11.3x, 9.0x) |
| Fusion of 2 voices, Chinese, 11 s | 1,198 ms | 1,042 ms | 110 ms (10.8x, 8.8x) | 102 ms (11.9x, 9.6x) |
| Fusion of 2 voices, English, 12 s | 1,189 ms | 1,025 ms | 112 ms (10.5x, 8.9x) | 105 ms (11.0x, 9.3x) |
| Fusion of 5 voices, Chinese, 11 s | 1,350 ms | 1,085 ms | 120 ms (11.1x, 9.0x) | 105 ms (12.8x, 10.3x) |
| Three sentences, Chinese, 25 s | 2,573 ms | 1,943 ms | 138 ms (18.2x, 14.1x) | 134 ms (18.9x, 14.6x) |
| Paragraph, Chinese, 52 s | 5,090 ms | 3,940 ms | 232 ms (22.3x, 17.4x) | 230 ms (23.1x, 18.0x) |
| Paragraph, English, 47 s | 4,577 ms | 3,583 ms | 284 ms (15.9x, 12.3x) | 280 ms (15.8x, 12.2x) |
| 500 characters, Chinese, 113 s | 10,808 ms | 8,318 ms | 436 ms (24.4x, 19.1x) | 452 ms (24.2x, 18.9x) |

## Several clients, Opus

Requests per second:

| Clients | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine, new voices | 13.0 | 20.7 | 30.4 | 39.2 | 42.7 | 42.5 |
| Engine, known voices | 13.5 | 21.8 | 32.5 | 42.6 | 46.1 | 46.2 |
| Upstream 1.0, one at a time | 1.22 | – | 1.25 | – | – | – |
| Upstream 1.0, up to 16 at a time | 1.23 | 1.71 | 2.09 | 2.46 | 2.75 | 2.72 |
| Upstream `master`, up to 16 at a time | 1.40 | 2.27 | 2.80 | 2.93 | 3.22 | 3.26 |

Seconds of speech per second:

| Clients | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine, new voices | 100 | 159 | 234 | 303 | 328 | 329 |
| Engine, known voices | 105 | 170 | 253 | 331 | 358 | 359 |
| Upstream 1.0, one at a time | 9 | – | 9 | – | – | – |
| Upstream 1.0, up to 16 at a time | 9 | 13 | 16 | 19 | 21 | 21 |
| Upstream `master`, up to 16 at a time | 10 | 17 | 21 | 23 | 25 | 25 |

Median time per request:

| Clients | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine, new voices | 73 ms | 94 ms | 129 ms | 183 ms | 337 ms | 687 ms |
| Engine, known voices | 71 ms | 93 ms | 124 ms | 180 ms | 347 ms | 638 ms |
| Upstream 1.0, one at a time | 662 ms | – | 3,308 ms | – | – | – |
| Upstream 1.0, up to 16 at a time | 808 ms | 1,090 ms | 1,421 ms | 2,305 ms | 4,309 ms | 8,979 ms |
| Upstream `master`, up to 16 at a time | 726 ms | 879 ms | 1,462 ms | 2,711 ms | 4,901 ms | 6,023 ms |

Time within which 95 of 100 requests are answered:

| Clients | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine, new voices | 117 ms | 148 ms | 202 ms | 312 ms | 553 ms | 930 ms |
| Engine, known voices | 114 ms | 141 ms | 186 ms | 289 ms | 508 ms | 856 ms |
| Upstream 1.0, one at a time | 1,285 ms | – | 3,580 ms | – | – | – |
| Upstream 1.0, up to 16 at a time | 1,238 ms | 1,893 ms | 2,956 ms | 4,986 ms | 8,520 ms | 14,716 ms |
| Upstream `master`, up to 16 at a time | 1,079 ms | 1,340 ms | 1,635 ms | 2,846 ms | 5,270 ms | 20,226 ms |

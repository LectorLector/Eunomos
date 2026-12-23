# 打包前要準備的執行檔

`build.ps1 -Runtime <資料夾>` 要一個這樣的資料夾：

| 位置 | 內容 | 來源 |
|---|---|---|
| `bin\llama\` | llama.cpp b13595，Windows x64 Vulkan 版 | github.com/ggml-org/llama.cpp 的 release |
| `bin\fluidsynth\` | FluidSynth 2.6.4 win10-x64-cpp11 | github.com/FluidSynth/fluidsynth 的 release |
| `bin\ffmpeg\ffmpeg.exe` | FFmpeg，LGPL 版，要有 libmp3lame | ffmpeg.org |
| `sounds\` | `MuseScore_General.sf3` 與它的授權檔 | ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General |
| `plugins\` | Surge XT 1.3.4（可攜模式，拿掉第三方音色）、Dragonfly 3.2.10、Airwindows Consolidated 2026-12-20 | 各專案的 GitHub release |

模型不放進安裝檔，程式第一次開啟時才下載（`eunomos/ai/fetch.py`）。

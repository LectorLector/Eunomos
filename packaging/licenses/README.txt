Eunomos 用到的東西與授權
================================

Eunomos 的程式以 GPL-3.0 授權（因為用了 GPL-3.0 的 pedalboard）。原始碼在同一個資料夾的 Eunomos-source.zip。
你用 Eunomos 寫出來的音樂是你的，可以商用。下面這些授權管的是軟體本身，不是你做的音樂。

模型（安裝後才下載）
  Qwen3.5-4B                       Apache-2.0   Alibaba Qwen 團隊；GGUF 由 Unsloth 轉檔
  Anticipatory Music Transformer   Apache-2.0   John Thickstun 等人，Stanford CRFM（music-large-800k）
    作者提醒：它是用公開的 MIDI 曲庫訓練的，偶爾可能寫出和訓練資料很像的旋律。
    要公開發表的作品，發表前請自己聽一遍，確認沒有和別人的歌太像。

聲音
  MuseScore_General SoundFont      MIT          Frank Wen、Michael Cowgill、S. Christian Collins 等人

插件（VST3，GPL-3.0）
  Surge XT、Surge XT Effects 1.3.4        https://github.com/surge-synthesizer/surge
  Dragonfly Reverb 3.2.10                 https://github.com/michaelwillis/dragonfly-reverb
  Airwindows Consolidated 2026-12-20      https://github.com/baconpaul/airwin2rack（原作 Chris Johnson，MIT）

程式
  llama.cpp b13595                 MIT          https://github.com/ggml-org/llama.cpp
  簡轉繁對照表（OpenCC）            Apache-2.0   BYVoid 等人
  LLVM OpenMP（libomp.dll）        Apache-2.0 WITH LLVM-exception
  FluidSynth 2.6.4                 LGPL-2.1     https://github.com/FluidSynth/fluidsynth
    隨附的 libsndfile              LGPL-2.1     https://github.com/libsndfile/libsndfile
      內含 FLAC、Ogg、Vorbis、Opus（Xiph.Org，BSD-3-Clause），以及 mpg123、LAME（LGPL）
    隨附的 SDL3                    zlib         https://github.com/libsdl-org/SDL
  FFmpeg 4.3.1                     LGPL-2.1     https://ffmpeg.org/releases/ffmpeg-4.3.1.tar.xz
    內含 LAME（LGPL）、dav1d（BSD-2-Clause）。以獨立程式執行，可以換成你自己的版本（bin\ffmpeg）。
  Qt 6、PySide6                    LGPL-3.0     https://code.qt.io
    以動態連結使用，可以換成你自己的版本（_internal\PySide6）。授權全文是 LGPL-3.0.txt，它建立在 GPL-3.txt 上面。
  pedalboard                       GPL-3.0      https://github.com/spotify/pedalboard
  其他 Python 套件的授權在 python 資料夾。
  Microsoft Visual C++ 執行階段    依 Microsoft Visual Studio 可轉散發條款

字型（SIL Open Font License 1.1）：授權檔在 _internal\eunomos\gui\theme\fonts。

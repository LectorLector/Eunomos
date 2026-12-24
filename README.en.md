# Eunomos

[繁體中文](README.md) ｜ English

Eunomos is a MIDI composing program for Windows. Describe the song you want; it talks the idea through with you, writes three main melodies to choose from, lays out the sections and then writes a complete draft. You can also start from a hummed phrase, or arrange and mix everything yourself. The AI models that compose run on your own computer. Once they are downloaded, no internet connection or account is needed.

![The main window: arrangement and mixer on the left, conversation on the right](docs/images/main.en.png)

**[Open the tutorial](https://lectorlector.github.io/Eunomos/en/)**: recordings of the real program, from installing it to finishing a song, with the result to listen to.

The name comes from Eunomos, a kithara player in Greek legend. A string broke during a contest, and a cicada landed on his instrument and sang the missing note.

## Features

- **Compose by conversation**: four steps (idea, melody, sections, draft), each of which can be changed or redone.
- **Turn humming into a song**: record a phrase, have it tidied into a melody and developed into a full piece.
- **Step by step**: eight small steps. You decide the melody and the shape; the program asks the questions and adds the other parts.
- **Piano solo**: the two hands are written separately, including fast passages.
- **Edit each section on its own**: open any section alone, loop it and change its notes, or select a few bars or notes and ask the AI to change only those.
- **Save at every step**: half-finished ideas, melodies and section layouts can be saved, kept in several versions and picked up later.
- **A full editing environment**: arrangement, piano roll, drum grid, mixer, effects, automation, recording and VST3 plugins.
- **English and Traditional Chinese**: both the interface and the conversation; switch in Settings.
- **Export**: WAV, FLAC, MP3, stems and MIDI.

The models write notes, not audio. The sound is played by the included instruments, so every note stays editable.

## Hardware

Both models run on your computer. Speed depends on the graphics card and memory.

| | Minimum (estimate) | Recommended |
|---|---|---|
| System | Windows 10, 64-bit | Windows 11, 64-bit |
| Graphics | Works without a dedicated card, but much slower | Vulkan support and 6 GB of video memory or more (NVIDIA, AMD or Intel) |
| Memory | 16 GB, with other large programs closed | 16 GB or more |
| Disk space | 10 GB | SSD with 20 GB or more; songs and audio add up |
| Internet | Only for the first model download | |

- The two models are never open at the same time. Measured use is about 3.0 GB of video memory for the language model and 2.3 GB for the music model.
- The test laptop has a Ryzen AI 7 350, 16 GB of memory and an RTX 5060 Laptop (8 GB). A one- to two-minute song takes about six to seven minutes from the first sentence to export; a piano solo takes more than ten.
- On the same laptop without the graphics card, both models run at 40 to 50 percent of the speed when measured alone. The time for a whole song has not been measured.
- Eunomos has only been tested on this one computer. Other graphics cards are untested.
- Arranging and mixing without AI needs neither a dedicated graphics card nor the model download.

## Download and install

1. Download `Eunomos_Setup_1.4.0.exe` from [Releases](https://github.com/LectorLector/Eunomos/releases/latest) (169 MB).
2. Run it. The installer is not digitally signed, so Windows may show "Windows protected your PC". Press "More info", then "Run anyway".
3. The first time Eunomos opens, press "Start download" in the conversation area to get the two models (about 5.9 GB to download, about 3.6 GB once installed). An interrupted download can be resumed.

The language follows Windows. To change it, open Settings and choose "Language"; it takes effect the next time Eunomos opens.

To upgrade, run the new installer. Existing projects are kept.

## Tutorial: your first song

The quickest way: press "Just write one" on the start screen, or type a sentence on the right, send it and press "Write the song". Eunomos decides whatever you left open, and a few minutes later there is a song to play and keep changing.

To decide more yourself, follow the steps below. "Write the song" is there at every step, so you can finish at any time.

**1. Talk about the idea**
Describe the song in the conversation area on the right. Eunomos asks one question at a time, such as where the music will be used or how it should feel. Press "Skip this" when you have no answer, or "Hear three melodies" to choose a melody next.
After the questions, what you said is collected on one page. Every box can be edited, and Eunomos decides whatever is left empty.

**2. Choose the main melody**
Listen to the three melodies. For each one you can change the lead instrument, the accompanying instrument and the tempo, or press "Rewrite this one". You can also type, for example "make the second one slower". Then press "Use no. 2".

**3. Check the sections**
The list shows the bars, strength and lead instrument of every section. All of them can be changed, and "×" removes a section. Press "Write the song"; this usually takes a few minutes.

**4. Listen and keep changing**
Press the space bar to play. To change something, say so in the conversation area:

- "Make the second section livelier"
- "The violin is too harsh"
- "Let the melody breathe"
- "Mix the whole song for me"

Every change can be undone with Ctrl+Z.

**5. Edit one section**
Double-click a section in the arrangement. The piano roll opens only that section; the others fade and cannot be changed by accident.

![The piano roll with one section open and the AI buttons above the notes](docs/images/section-roll.en.png)

- **By hand**: click to add a note, drag to move it, right-click to delete it. Notes you change show a bright line on the left, and the AI never touches them. Press "Unlock" to let it.
- **Select**: hold Shift and drag over the bar numbers to select bars, or drag a box around notes.
- **Ask the AI**: type what you want, such as "simpler" or "end softly", and press "Change as described".
- **Rewrite**: "Rewrite this" writes new notes for the selection, and "Another version" switches between the versions written at the same time. Check "All tracks" to include the other instruments.

**6. Save**
Press Ctrl+S at any time, even while still talking about the idea. Saved ideas are under "Open idea…" in the menu at the top left, and several can be kept side by side. The project folder also holds a text file with what you said, the chosen melody and the section layout.

**7. Export**
Press "Export" at the top right and choose a format.

## Other ways to start

- **Use your own melody**: press "Hum or play it" on the start screen. Hum, play the computer or a MIDI keyboard, or choose an existing recording. Then press "Write the song". If something was misheard, "Correct" lets you change the key, tempo and pitch. A short phrase becomes the motif of the whole piece; with longer humming, every phrase is used.
- **Step by step**: one small thing at a time, and any step can be left to the program.
- **Piano solo**: type "write a virtuoso piano solo", or choose it under "Options".
- **Set conditions first**: "Options" fixes the tempo, meter, key, style, instruments and length.
- **Without AI**: press "New…" on the start screen and arrange by hand.
- **With commands**: switch the input to "Cmd", or press Ctrl+K to search. The [command list](docs/指令.md) is in Chinese; the search shows English descriptions.

## Questions

**Is anything uploaded?**
No. The program only goes online to download the models. Recordings and projects stay on your computer.

**Where are the files?**
The program, models, settings, projects and exports are all in the installation folder (`%LOCALAPPDATA%\Programs\Eunomos` by default). The project and export folders can be changed in Settings. Uninstalling keeps projects, exported music and settings, and asks whether to delete the models.

**Can I use my own plugins?**
Yes. Surge XT, Dragonfly Reverb and Airwindows Consolidated are included. Press "Scan this computer" in Settings to use the VST3 plugins already installed.

**Can I use the music commercially?**
The included sounds and plugins all allow it. The music model was trained on public MIDI collections and may occasionally write something close to an existing song, so check before you publish.

**The models won't open. What can I do?**
This usually means there isn't enough memory. Close other large programs and try again.

## Current limits

- In English, the language model first translates what you type into Chinese and works from that, and the translation is sometimes inexact. Everything you said can be corrected on the page it is collected on.
- The language model sometimes misunderstands a requested change. Undo it, or use the buttons instead.
- There is no staff notation and no MIDI controller mapping.
- With external VST3 instruments, live playing uses a piano sound until the track has been rendered.

## License

The code is licensed under [GPL-3.0](LICENSE). Music made with Eunomos belongs to the person who made it. Licenses of the included components are listed in [packaging/licenses](packaging/licenses/README.txt).

## Development

```
python -m venv .venv
.venv\Scripts\pip install -e ".[audio,gui,dev]"
set EUNOMOS_HOME=<folder with bin, sounds, plugins and models>
.venv\Scripts\python -m eunomos.app --gui
.venv\Scripts\python -m pytest
```

To build the installer: `packaging\build.ps1 -Runtime <folder> -Python <python.exe of the venv>`. The files it needs are listed in [packaging/RUNTIME.md](packaging/RUNTIME.md).

The source and its comments are in Traditional Chinese. English text is kept in `assets/english.json`; the test suite reports any sentence on screen that has no English.

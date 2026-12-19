# SR Upscale

This is a native Windows, pure C++ AI upscale tool. No Python dependencies, no cuDNN, no cuBLASLt, just native CUDA kernels the hardcore way. Needs Windows 11 (64-bit) and a GeForce RTX 30-series card or newer; tested on an RTX 5090.

![SR Upscale in the dark theme: a ×4 upscale, before and after](img/dark.jpg)

## Why SR Upscale

- Native Windows (WinUI 3) and native C++: fast, responsive, no external dependencies. Nothing to download except the model weights of your choice.
- Low-level work in native CUDA kernels: no cuDNN, no cuBLASLt, just CUTLASS and native CUDA kernels. Bonus: you only need what you already have, the graphics driver. There is nothing else to install; it "just works".
- Small for what it does, because it does not carry the cuBLASLt DLL (about 460 MB on its own): the whole zip is about 80 MB.
- INT8 weights stay INT8 on the GPU. The transformer's linear layers multiply in INT8 on the tensor cores, so the weights take about 4.3 GB of GPU memory instead of 8.2 GB.
- Optional INT8 attention (Settings > Engine) makes each tile about 7 % faster with no visible quality cost (measured on an RTX 5090, INT8 model, ×4).

## Supported models

Currently, Kandinsky ImageSR 2.0 by Kandinsky Lab, BF16 and INT8 checkpoints. Go for the INT8 one unless you have a beefy GPU and want to squeeze the last drop of quality (that your bare eye won't see anyway, but who am I to babysit you).

The INT8 model needs about 6.6 GB of free GPU memory, the BF16 model about 10.3 GB. The repacked checkpoints from art0123/Kandinsky-SR on Hugging Face work too, at ×2 and ×4 only. Finished tiles are kept in system RAM, about 13 bytes per output pixel (180 MiB for a 5120×2880 result).

Speed on an RTX 5090, ×4, per 1024 px output tile: about 0.26 s with the INT8 model, 0.36 s with BF16.

The model weights are not part of SR Upscale and come with their own licence: see [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) on Hugging Face.

## What it's built on

The idea came from [AGSoft Kandinsky Image SR Upscale](https://github.com/Art-xmaster/AGSoft-Kandinsky-Image-SR-Upscale), an MIT-licensed tool with only the binaries published. It had no INT8 path: 8-bit weights were unpacked into FP16 in VRAM for no good use, so the INT8 file saved disk space and nothing else. I decided to make it right. No code is shared; SR Upscale is written from scratch against the model authors' Python reference.

- **Engine:** C++ and CUDA. The transformer, the VAE, tiling and blending are written for SR Upscale. Images are read and written through Windows Imaging Component. The CUDA runtime is linked in statically.
- **[CUTLASS](https://github.com/NVIDIA/cutlass)** (NVIDIA, BSD-3-Clause): every matrix multiply, in the transformer and in the VAE, and the VAE's convolutions. Also the memory-efficient attention kernel, used when FlashAttention-2 is switched off.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** 2.7.4 (BSD-3-Clause): the default attention kernel.
- **[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)** 0.2.44 (Comfy-Org, Apache-2.0): the INT8 path. Its kernels quantize the activations and run the INT8 matrix multiplies of the INT8 model, and its SageAttention kernels do the optional INT8 attention.
- **[libwebp](https://chromium.googlesource.com/webm/libwebp)** 1.6.0 (Google, BSD-3-Clause): the lossless WebP encoder, linked in statically.
- **Windows App SDK (WinUI 3)** (Microsoft): the desktop app. Chosen for native DPI scaling and a native dark theme, with nothing foreign-looking like Qt. It ships self-contained in `res\`, so nothing gets installed.

Licences and notices for all of these are in `THIRD_PARTY_NOTICES.md` and the `licenses` folder.

## How to use

Get the zip from [Releases](https://github.com/aoleg/SR-Upscale/releases), unzip it anywhere, launch `SRUpscale.exe`. Nothing is installed; settings go into `SRUpscale.ini` beside it. The executables are not code-signed, so Windows SmartScreen may complain on the first start: More info, Run anyway. Or right-click the zip before unpacking, Properties, Unblock.

Choose where the weights go. If you already have the weights downloaded somewhere, like your ComfyUI `diffusion_models` folder, point SR Upscale to that folder (Choose folder... in the model list); it looks through its subfolders too. It tries to find the VAE automatically: in the models folder itself, then in a `vae` folder up to three levels above it, which is where ComfyUI and SwarmUI keep it. Or just click to download the weights into the tool's own `models` folder; a model download fetches the VAE too if there is none. Downloads can be paused and resumed, and each file is checked against its SHA-256 when it is done.

After that, just open a single image or a folder, or drop an image or a folder onto the main window. A preview starts in the background, one tile at a time: the tiles under the view are upscaled for real, as long as there are no more than 16 of them (Settings > Engine). A big picture at Fit has more than that, so click into it to zoom in and preview that part. Click Upscale (Ctrl+Enter) to finish the run and save the image; the preview tiles are reused, not computed again. Esc cancels at once and keeps the finished tiles, so the next Upscale carries on from there. By default, the upscaled images are saved alongside the originals as `<filename>_upscaled.png`; a second upscale of the same picture becomes `<filename>_upscaled_2.png`, and nothing is overwritten. PNG is the default; Settings > Output switches to JPEG or lossless WebP.

![SR Upscale in the light theme: a ×4 upscale, before and after](img/light.jpg)

Tip: upscaled pictures embed the upscaling parameters, in all three output formats. If you drop a folder that mixes originals and upscales, the upscales are skipped; they are detected by the result suffix (`_upscaled` unless you changed it; numbered ones too, in any of the three output formats) or by that record (which also catches a result that was renamed). The queue says how many were skipped and offers to include them. If you drop a single upscaled picture into the window, it loads the upscale parameters (Undo puts yours back). If the original picture still sits alongside under its recorded name, and its SHA-256 matches the one in the record, it is loaded as well, so you get before and after. Without the original, the result is just shown; Use as source turns it into a normal picture to upscale again.

## The knobs and buttons

![The Upscale settings, with Restore colors on Auto](img/restore-colors.png)

- **Model:** the checkpoints found in the models folder, plus the commands Choose folder... and Download... at the bottom of the list. The line under it says what is loaded and how much GPU memory it takes.
- **Eject** (top row): unloads the model and frees GPU and system memory. Press it again, or press Upscale, to load the model back.
- **Scale:** 1x, 2x or 4x. The art0123 checkpoints have no 1x.
- **Creativity:** 0 to 8, default 4. How much new fine detail the model draws. Lower keeps the original look; higher adds pores, hair and texture, and also sharpens the noise already in the picture. Each step is one of the model authors' nine calibrated presets for the scale; there is nothing in between.
- **No Seed, no Denoise:** the model is one deterministic step, so a seed would change nothing: the same picture with the same settings gives the same result. AGSoft's Denoise mixes noise in before that step; that greys and alters the picture and removes no noise, so it is not here.
- **Fidelity:** 0 to 1, default 0. A per-pixel mix of the upscaled result with the original enlarged with bicubic: 0 is the upscale alone, 1 is the bicubic original. Use it to tone the model down.
- **Restore colors:** Auto, Always or Never, default Never. Corrects the colours of faded prints: a small colour model looks at the whole picture once and works out one correction for it (curves and a colour balance) that takes away the cast and gives a print its blacks and whites back. It changes colours and tones, never detail. Auto judges how sure it is that the picture needs it: it corrects clear fades in full, leaves alone clean photographs and pictures with only a slight cast (which may simply be the look of the period), and gives the uncertain cases in between a share of the correction to match. Always corrects every colour picture in full. Black-and-white and toned pictures are left as they are in both. The estimate is made once per picture, on the CPU, from the picture the model upscales.
  - **Color model:** the colour models in the program's `res\color` folder. There is one for now, *Faded prints*, so the list is greyed out.
  - **Keep tint:** 0 to 1, default 0. How much of the original's tint is given back; the model already keeps a quarter of it. Brightness and contrast are corrected either way.
- **Sharpen:** 0 to 2, default 0.20, applied after the model. **Method:** Edge-aware (bilateral), the default, sharpens texture and fine detail but leaves strong edges alone, so they get no halo; Unsharp mask is the classic, at a 0.5 px radius; Deconvolution reverses a slight blur; High pass works at a wider radius (2 px), so it adds local contrast more than crispness; Wavelet / multiscale sharpens three scales of detail, the finest the most.
- **Color fix:** None, Wavelet or AdaIN. Pulls the colours back to the original's if the model shifted them. Wavelet takes the colours from the original and keeps the model's detail; AdaIN matches the per-channel average and contrast of the whole picture, so on a partial preview it is approximate until every tile is done.
- Color fix, Fidelity, Restore colors and Sharpen are applied on the CPU after the model, in that order, so changing them shows at once and costs no GPU time. A result's parameter record keeps them, Restore colors with the model and the share of the correction that was applied, and opening the result again restores them.
- **Resize before:** shrinks or enlarges the source before the upscale. Mode: by width, height, width and height, longest side or shortest side. Fit (width and height only): proportional, stretch or crop. When: always, only if larger, only if smaller. The line under it shows the resulting sizes.
- **Resize before > Auto (training buckets):** makes each picture fit a bucket of a LoRA trainer, for training sets. See *Training buckets* below.
- **Files in parallel:** 1 to 8, default 2. How many files are in flight in a batch: decoded ahead and written behind while the GPU works on one. The GPU still upscales one file at a time; 2 keeps it busy, more rarely helps.
- **Save automatically:** on by default. Off, nothing is written until you use Save as (Ctrl+S).
- **The viewer:** click toggles between Fit and 100 %, drag pans, the wheel zooms up to 400 %. Drag the divider to compare before and after; hold B to see the whole "before".
- **Shortcuts:** Ctrl+O open, Ctrl+Shift+O open folder, Ctrl+S save as, Ctrl+Enter upscale, Esc cancel, Ctrl+C copies the result, Ctrl+V pastes a picture into the queue. Right-click a queue row for Show in folder, Remove and Clear all.

## Settings

The gear at the top right.

### Engine

![Settings, Engine](img/settings-engine.png)

- **INT8 attention (approximate, faster):** off by default. Runs attention on the INT8 tensor cores (SageAttention): Q and K are quantized to INT8 per block and V per channel, with the softmax kept in float32. About 7 % faster per tile on an RTX 5090, with either model. It is not the reference's arithmetic: it measures up to 0.6 dB further from the reference on small pictures, and a side-by-side check by eye found no difference.
- **FlashAttention-2:** on by default. Off, the reference's own (memory-efficient) attention kernel runs instead; same quality, slower.
- **Fused INT8 kernels (INT8 checkpoints):** on by default. Off, an INT8 checkpoint is expanded to BF16 when it loads, the AGSoft way: it then needs as much GPU memory as the BF16 model. Greyed out for a BF16 model.
- **Tile overlap:** 0.05 to 0.75 of a tile, default 0.25. How far neighbouring tiles overlap so their seams blend. More overlap means more tiles and a longer run.
- **Preview tiles at most:** default 16. The preview runs only when the view holds no more than this many tiles.
- Changing any of these discards the tiles already computed.
- **Graphics cards:** the NVIDIA cards in the PC, by name and memory; tick the ones to use (default: the first card). With several ticked, each card holds its own copy of the model, so each needs the free memory the model needs, and the cards share the tiles of every picture, each taking the next tile when it finishes one. The program then also uses more RAM: with the INT8 model and two cards, about 12 GB at its peak instead of 6 GB. Cards of different models compute slightly different pixels (a change about as small as switching FlashAttention-2 off), so a picture done on several cards is not bit-for-bit the same as one done on a single card, or as the same picture done again. A card the engine cannot use (older than RTX 30) is shown greyed out. Changing the cards reloads the model; tiles already computed are kept. The choice is remembered per card, so it still holds when the cards are numbered differently.

### Models

![Settings, Models](img/settings-models.png)

The models folder (Default puts it back to `models` beside the program) and the VAE folder (Find automatically searches again). Below them, what was found, and a Download button for each official file that is missing, with the GPU memory it needs. Scan again picks up files copied in while the app runs.

### Output

![Settings, Output](img/settings-output.png)

Where results go: beside the image, in one folder, or in a copy of the folder tree. In one folder, the subfolders of a folder you dropped are recreated under it, so files with the same name do not collide. The suffix is `upscaled` by default; files ending in `_<suffix>` are skipped when you drop a folder.

**In a copy of the folder tree** is made for image sets, such as a training set with captions:

- A dropped folder `D:\Sets\pick` is upscaled into `D:\Sets\pick_upscaled` (the folder's name, then `_<suffix>`), with the same subfolders. A result keeps its picture's name, with the extension of the chosen file type: `bw\photo.jpg` becomes `pick_upscaled\bw\photo.png`. A file dropped on its own goes into a copy of its folder the same way.
- *Where the copy goes:* empty, the copy goes beside the folder; Browse puts it in another folder (`E:\Out\pick_upscaled`), and Beside the folder empties the box again.
- **The files that belong to a picture come along:** every other file in its folder with the same name before the extension (`photo.txt`, `photo.caption`, `photo.json`, ...) is copied beside its result once the result is written. Pictures the app can open are not copied as companions, nor trainer caches (`.npz`, `.safetensors`). Other files (such as a `tree.txt` listing) are not copied, and folders without results are not made. Names are kept as they are, and an existing file is never replaced; a companion that cannot be copied is noted on the picture's row, and the result stays.
- **Stop and go on later:** a result that is already in the copy counts as done. Click Upscale again and only the pictures without a result are upscaled; the others show *Done earlier* and are not touched, but companions missing beside them are copied.
- **Two pictures, one result name:** `photo.jpg` and `photo.png` in one folder would both become `photo.png`. The first in the queue is upscaled; the other is marked *not upscaled* with the first one's name. Results are never numbered in this mode.
- **Nothing is written in the folder being upscaled:** a run whose copy would land inside a dropped folder, be that folder, or contain it (for example a copy folder chosen inside the set) does not start, and the message says why.

**Save black-and-white sources as greyscale** (off by default): when the source is black and white, the result is saved with one channel (an 8-bit greyscale PNG, a one-channel JPEG; WebP has no grey mode and stores the same value in R, G and B). The model adds a slight tint to such pictures; this takes it out, and the files are smaller. Toned prints (sepia, cyanotype) count as black and white, and their tone is dropped on purpose: what decides is whether colours differ at the same brightness, which a single overall tint does not do. It applies to every place results go and to Save as.

The file format: PNG (the default), JPEG or WebP (lossless).

- **PNG** is lossless.
- **JPEG** makes much smaller files. JPEG quality (1 to 100, default 95) appears when JPEG is chosen. Colour is kept at full resolution (4:4:4, no chroma subsampling).
- **WebP (lossless)** keeps every pixel like PNG, in a file usually smaller (by 25 to 32 % on upscaled photographs), and saves quickly (about 0.2 s for 4 megapixels, writing included), but is limited to 16383 pixels on a side. Windows 10 needs the WebP Image Extension from the Microsoft Store to show WebP files; Windows 11 has it.

Every result stores the settings it was made with, whatever the format, so opening it again restores them: a PNG in a text chunk of its own, a JPEG or WebP in its XMP metadata, beside the source's own (other programs show and decode the file as usual). Save as offers all three types, whatever is set here; a name typed with `.png`, `.jpg` or `.webp` is saved in that type.

### Advanced

![Settings, Advanced](img/settings-advanced.png)

**Training buckets** apply when Resize before is *Auto (training buckets)*:

- **Trainer:** AI Toolkit or Musubi Tuner: whose bucket sizes the pictures are cropped to.
- **Resolution:** 2048, 1536, 1280, 1024 (the default), 768 or 512: the tier each picture aims for.
- **When a source is too small:** *Lower tier* (the default) or *x4, then lower tier*.
- **Minimum tier:** 512 by default, never above the resolution. A source too small even for it is skipped.
- **Faithful recipe:** *Slightly reduced* (the default) gives the model a little less than the bucket, in whole tiles, at about half the time; *Full size* gives it the whole bucket and reduces the output by half.
- **Detail and grain:** a slider from *Faster* (0) to *More faithful* (2), default 1: how much fine detail or film grain makes a picture get the faithful recipe instead of the cheap one (see *Which recipe* below).

## Training buckets

*Resize before > Auto (training buckets)* prepares a set for training a LoRA. Each picture goes to the family of aspect ratios nearest its own (9:16, 2:3, 4:5, 1:1, 5:4, 3:2 or 16:9) and is cropped to the bucket the trainer would use for it, so the trainer does not crop or rescale it again. The crop is centred, or a third from the top for portrait buckets.

- **Which tier:** from the resolution set in Settings > Advanced down to the minimum tier, the first whose bucket the crop reaches at x2 (within 3 %), or at x4 when *x4, then lower tier* is chosen. Tiers below the resolution go into the same folders. A source too small for the minimum tier is skipped, not failed: its row says *Skipped: too small for 512*.
- **Which recipe:** each picture gets one of two. The *cheap* one gives the model half the bucket and takes the model's x2 output as it is: the fastest, and it smooths what lies below the model's input size, which is what removes the dots of a printed screen. The *faithful* one gives the model more of the source (see *Faithful recipe* above), so fine detail and film grain survive. Three numbers, measured on each picture before it goes to the model, decide:
  - *screen score*: how strongly a regular dot pattern (a printed halftone screen) stands out in the picture's spectrum, on up to 36 patches of 256 x 256 across the whole source. A score of 10 or more means a printed screen: always the cheap recipe.
  - *top*: the fine detail the cheap recipe would lose, the standard deviation of the crop at bucket size minus the crop at half size enlarged back.
  - *grain*: the noise in the flattest fifth of the picture, after a slight blur is taken away.
  - A crop smaller than its bucket always gets the faithful recipe (there is nothing to spare); a picture that needs x4 has no choice. Otherwise the faithful recipe when *top* or *grain* is above the slider's value: top 9.0, 7.0 or 6.0; grain 4.0, 3.0 or 2.5, for 0, 1 and 2. Measuring takes about a tenth of a second per picture.
- **What the model gets:** the crop is reduced to the recipe's input, never enlarged; after the model, Colour fix, Fidelity and Restore colors, the result is resampled to the bucket exactly. Both reductions take, for each output pixel, the plain average of the source pixels whose centres fall inside it (the box filter of the Pillow library, with which the recipes were tested): softer filters, an exact area average included, lose part of the grain and the finest detail. The same size is copied as it is; an enlargement, at most 3 %, is Mitchell. A transparent source is put on white.
- **In the window:** Scale is set per picture and greyed out; Sharpen is off (it does not belong in a training set); Creativity is the mode's own (1 by default) and the ordinary one comes back when you leave the mode. The line under the mode names the trainer and resolution. A saved row reads *Saved; 1152 x 768, faithful* or *Saved; 1152 x 768, cheap*, with *at tier 768* when a lower tier was used. The viewer's *before* is the crop.
- **The report:** with *In a copy of the folder tree*, the copy's top folder gets `_sr-upscale-report.csv` (UTF-8, comma-separated, one header): one line per picture saved, skipped or failed, written as each one finishes. It lists the source and result, the source size, the trainer, resolution and tier, the bucket, the crop box, the scale, the recipe and the model's input size, the tiles, Creativity, whether the picture is black and white, the screen score and its period in pixels, top and grain (for a crop at least as large as its bucket), the slider, and with Restore colors on the share of the colour correction applied and the colour change the model measured; a saved row's note says why it got its recipe (*screened*, *detail*, *grain*, *plain*, *smaller than its bucket*). A resumed run adds lines for the new pictures only. Other output locations write no report.
- Each result's stored settings include the mode, its settings and what it did with the picture, so opening a result restores the mode.

## Batch mode

It just works. Drop or open a folder, click Upscale, and it goes through every image in it, subfolders included. Earlier results are skipped (see the tip above), and so is a copy of a folder tree found beside its source folder (`pick_upscaled` beside `pick`); the status line says so. For a set to be upscaled into a copy of itself, with captions and other companion files, and to be stopped and continued later, choose *In a copy of the folder tree* in Settings > Output. A file that fails is marked in the queue and the run moves on to the next one. Files dropped during a run are added to the end of the queue; they are not part of the run in progress, so click Upscale again when it ends. The progress shows on the taskbar button too, and the PC does not go to sleep during a run.

Supported formats are whatever Windows itself can open: JPEG, PNG, TIFF, BMP, GIF, WebP, JPEG XR and ICO out of the box; HEIC, AVIF and camera raw files once the matching image extension from the Microsoft Store is installed. Only the first frame or page of a multi-frame file is used. EXIF orientation is applied, and colour profiles (RGB, grey and CMYK) are converted to sRGB. The output is an 8-bit sRGB image without transparency: PNG by default, or JPEG or lossless WebP (Settings > Output).

## The command-line tool

`srupscale-cli.exe` sits next to the app and runs the same engine. It does one file per call, with no queue and no model search: you give it both model files.

```
srupscale-cli upscale <input image> <output image> --transformer <file> --vae <file> [options]
```

The output's extension sets the file type: `.png`, `.jpg` or `.jpeg` (JPEG, 4:4:4) or `.webp` (lossless WebP, at most 16383 pixels on a side). Any other extension is refused. All three carry the parameter record (see `info`).

- `--scale 1|2|4`: default 4 (the app's default is 2x).
- `--creativity 0..8`: default 4.
- `--overlap 0.25`: tile overlap, as a fraction of the tile: above 0 and below 1.
- `--attention flash2|mea|int8`: FlashAttention-2 (default), the reference's own kernel, or INT8 attention.
- `--int8 fused|dequant`: for INT8 checkpoints. `fused` (default) keeps the weights in INT8; `dequant` expands them to BF16 at load.
- `--gpu 0|1|0,1|all`: the CUDA device(s) to use, numbered as `srupscale-cli gpu` lists them; default 0. With several, each loads the models and they share the tiles (see Graphics cards above), and the run ends with each card's tile count and time per tile.
- `--quality 1..100`: JPEG quality, default 95. Refused for PNG and WebP output.
- `--metadata`: copy the source's metadata into the result: EXIF, XMP and text into a PNG, EXIF and XMP into a JPEG or WebP. Off by default, unlike the app.
- `--no-record`: write the result without the parameter record.

An existing output file is overwritten, but never the input picture: an output path that names the input is refused. An option the command does not know (a typo such as `--sacle`) stops it with an error and exit code 2. Fidelity, Restore colors, Sharpen, Color fix and Resize before are app-only (`color` below does Restore colors on its own). Ctrl+C stops a run within a fraction of a second. Notes about colour profiles go to stderr, and the timings and GPU memory use go to stdout.

```
srupscale-cli info <file.safetensors | result.png> [...]
```

Tells you what a model file is and whether it can be used. Given a PNG, JPEG or WebP written by SR Upscale, it prints the stored record. The exit code is 1 when a file is not usable.

```
srupscale-cli gpu
```

Lists the CUDA devices with their compute capability and memory, and marks the ones that are not supported. These are the numbers `--gpu` takes; CUDA may number the cards differently from other tools such as nvidia-smi. Running `srupscale-cli` with no arguments prints the usage and the same list.

```
srupscale-cli color <input image> <output.png> --model <colour model> [--mode auto|always] [--weight 0..1] [--keep-tint 0..1] [--gpu 0|cpu] [--json <file>]
```

Restores the colours of a faded print without upscaling it, with the model the app's Restore colors uses (`res\color\faded-prints-1.safetensors`). `--mode auto` (the default) corrects a picture as far as it is sure it needs it (as Auto in the app), `always` in full; `--weight` sets the share directly. `--keep-tint` is the app's Keep tint. The model runs on GPU 0 by default, or on the CPU with `--gpu cpu`, which is nearly as fast. It prints what it measured (the colour change, the measures Auto weighs, its score and the weight it chose); `--json` writes the transform. Unlike the app, `always` also corrects black-and-white pictures.

Other commands and options in the usage text are for development.

For a batch from the command line, loop in PowerShell from the folder with the images. Each call loads the model again, which takes a couple of seconds:

```powershell
$sr = "D:\SR Upscale"
Get-ChildItem *.jpg | ForEach-Object { & "$sr\srupscale-cli.exe" upscale $_.FullName "$($_.BaseName)_x2.png" --scale 2 --transformer "$sr\models\Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors" --vae "$sr\models\Kandinsky-ImageSR-2.0-VAE.safetensors" }
```

## Troubleshooting

- **"Windows protected your PC":** SmartScreen, because the executables are not signed. More info, Run anyway; or unblock the zip (Properties, Unblock) before unpacking.
- **"Engine not found" or "Engine cannot start":** files are missing from `res\`. Copy the whole folder again; `SRUpscale.exe` does not work on its own.
- **"no CUDA device", or "is older than the minimum, 8.6":** update the NVIDIA driver. Cards older than the RTX 30-series are not supported.
- **"Not enough free graphics memory":** close whatever else uses the GPU (games, other AI tools, video in a browser), or switch to the INT8 model. SR Upscale refuses to start rather than spill into system RAM.
- **A run suddenly crawls:** another program took GPU memory during the run and the driver moved part of it into system RAM. Cancel, close that program, Upscale again: finished tiles are kept.
- **"The graphics card stopped responding":** the model was unloaded; press Upscale to load it again. If it keeps happening, update the driver and drop any GPU overclock.
- **"The system is out of memory" or "This picture may not fit in memory":** finished tiles are kept in system RAM. Close memory-hungry programs, or shrink the source with Resize before.
- **The model list is empty although the files are there:** only files the engine recognises are listed, up to four folder levels deep. Check a file with `srupscale-cli info <file>`, then Scan again in Settings > Models.
- **"No VAE found":** use Choose VAE folder... or Download VAE... under the model box.
- **"Models folder not found":** the folder you chose is gone or on a drive that is not connected. Connect the drive, choose another folder, or use the program's own `models` folder, which SR Upscale creates next to `SRUpscale.exe` when it is missing.
- **"Models folder cannot be created":** the program's own `models` folder is missing and SR Upscale cannot write to its own folder, for example under Program Files. Move the SR Upscale folder to a place you can write to, or choose a models folder elsewhere.
- **A download stopped or failed:** Resume continues from where it stopped. A file that fails its SHA-256 check is deleted; download it again. Downloads use the Windows proxy settings.
- **No preview:** the view holds more than 16 tiles. Zoom in, or raise Preview tiles at most in Settings > Engine.
- **1x is missing:** the art0123 checkpoints have no 1x; use an official one.
- **A folder's images are skipped:** they end in `_upscaled` or carry a record. Use Include them in the queue.
- **"Windows cannot open … as an image":** install the codec (HEIF, AVIF or Raw Image Extension) from the Microsoft Store, or convert the file.

## What it writes and sends

- **Upscaling metadata:** the settings, the model files' names and fingerprints, the source file's name and its SHA-256. Every result carries it (a JPEG or WebP in its XMP metadata): the app always writes it; the command-line tool leaves it out with `--no-record`. Most editors drop it when they save the picture again.
- **The source's metadata is copied** into the result: EXIF, XMP and text (a JPEG or WebP result gets the EXIF and XMP), which can include the camera, the date and the GPS location. The orientation is reset (it is already applied to the pixels) and the embedded thumbnail is dropped. Strip it before you share a result if that matters to you.
- **Network:** only model downloads from Hugging Face, and only when you click Download. No telemetry, no update checks.
- **Disk:** results go beside the images, into the output folder you set, or into a copy of the folder tree (with copies of the pictures' companion files, and `_sr-upscale-report.csv` in Auto (training buckets)); models go into the models folder; settings go into `SRUpscale.ini` beside the program. A pasted picture is kept in a temporary folder until the app closes. There are no logs.
- **Removing it:** delete the folder.

## Licence

SR Upscale is MIT-licensed, (c) Oleg Afonin; see `LICENSE`. The model weights are not part of SR Upscale and come with their own licence. Third-party components and their licences are listed in `THIRD_PARTY_NOTICES.md` and the `licenses` folder.

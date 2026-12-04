# Third-Party Models & Open-Source Notices — Subtitle Studio 2.0

Subtitle Studio 2.0 bundles only open-source runtime frameworks in the desktop installer. AI speech recognition and linguistic model weights are downloaded or imported locally on demand through the Model Manager and retain their respective licenses:

1. **OpenAI Whisper Large-v3 / Systran Faster-Whisper CTranslate2 (`Systran/faster-whisper-large-v3`)**
   - License: MIT
   - Role: Multilingual ASR, English technical loanword preservation, and acoustic word timing (`ctranslate2`).

2. **AI4Bharat IndicConformer ONNX (`OpenVoiceOS/ai4bharat-indicconformer-mr-onnx`, `OpenVoiceOS/ai4bharat-indicconformer-hi-onnx`)**
   - License: MIT (AI4Bharat IndicConformer architecture + OpenVoiceOS ONNX export)
   - Role: Native Marathi and Hindi Devanagari acoustic CTC speech recognition and frame alignments (`onnxruntime` / `onnx-asr`).

3. **Whisper-Hindi2Hinglish-Apex (`abhayhadez/anchor-hinglish-apex-ct2`)**
   - License: Apache-2.0
   - Role: Natural Romanized Hinglish ASR specialization.

4. **PCS 47-Language Punctuation Restoration (`1-800-BAD-CODE/punct_cap_seg_47_language`)**
   - License: MIT / Apache-2.0 (model & `punctuators` runtime)
   - Role: Word-invariant sentence capitalization and punctuation restoration across Devanagari and Latin scripts.

5. **Stanford Stanza UD Parsers (`stanfordnlp/stanza`)**
   - License: Apache-2.0
   - Role: Universal Dependencies syntactic clause analysis for natural subtitle cue segmentation.

6. **TorchAudio MMS Forced Aligner (`torchaudio.pipelines.MMS_FA`, optional fallback)**
   - License: BSD-2-Clause (`torchaudio`) / CC-BY-NC-4.0 (Fairseq MMS checkpoint metadata; confirm commercial license terms before redistributing weights).
   - Role: Invoked only when primary tokens lack acoustic timestamps; never bundled in installer.

7. **Core Desktop & Audio Frameworks**
   - **Tauri 2**: MIT / Apache-2.0
   - **FastAPI / Pydantic / Starlette / Uvicorn**: MIT / BSD
   - **PyRNNoise / RNNoise**: BSD-3-Clause
   - **FFmpeg**: LGPL / GPL depending on static build configuration — do not redistribute GPL builds in proprietary binary-only distributions without matching source compliance notes.

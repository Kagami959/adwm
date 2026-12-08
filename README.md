# Speech Watermark Recovery under Unknown Regeneration Paths

Acoustic–Duration Watermarking (ADWM) embeds the same eight-bit payload in two speech representations, one based on syllable duration and the other on neural codec residuals. These properties can survive different forms of speech regeneration. The receiver first checks the acoustic candidate using a checksum and a learned watermark-presence score. If those checks fail, it attempts to recover the payload from syllable timing. The receiver can abstain when neither candidate meets its acceptance criteria. [Audio examples](https://kagami959.github.io/adwm/).

## Implementation

| Component | Entry points | Role |
| --- | --- | --- |
| Duration embedding | [duramark_noref_embed.py](core/duramark_noref_embed.py) and [llm.py](third_party/DuraMark/duramark/tts/llm/llm.py) | DuraMark cycles through the eight payload bits as it synthesizes successive syllables. Before sampling each duration token, it masks tokens whose frame count does not satisfy `duration % 4 == 2 * bit`. |
| Acoustic embedding | [serial_embed.py](core/serial_embed.py) | The embedder prepends an eight-bit CRC to the payload and passes the resulting four groups of four bits to VoiceMark. It preserves the first layer of the residual vector quantizer (RVQ) and applies watermark updates to the subsequent layers. |
| Candidate extraction | [extract_features.py](core/extract_features.py) | The acoustic detector predicts the four message groups. It applies a sigmoid to each frame-level presence logit, then averages the resulting scores. The duration detector uses the Mandarin transcript to estimate syllable durations and scores each estimate by its relative distance to the two sets of valid frame counts. |
| Detector training | [train_detector.py](core/train_detector.py) and [train_detector_presence.py](core/train_detector_presence.py) | The first stage trains the detector to decode the message. The second stage jointly trains message decoding and watermark-presence estimation. Unwatermarked recordings contribute only to the presence loss. In the joint stage, the default presence-loss weight is `lambda_pres=0.5` and the default probability of including a negative example in an update is `neg_prob=0.5` when negative examples are available. |
| Payload recovery | [receiver.py](core/receiver.py) and [recover.py](core/recover.py) | The receiver accepts the acoustic candidate if the CRC matches and the presence score exceeds 0.73. Otherwise, it uses the duration candidate if extraction covers all eight payload positions and the mean absolute duration score exceeds 0.30. It sums the syllable scores assigned to each bit position to decode that bit. If neither branch passes, it abstains. |
| Evaluation | [e0_analysis.py](experiments/e0_analysis.py) and [wf_train_ablate.py](experiments/wf_train_ablate.py) | These scripts compare candidate selection rules, analyze recovery and false acceptance by branch, and support training ablations that freeze selected detector parameters. |

## Reproduce the training and evaluation

1. Follow the [environment and two-stage training guide](docs/training.md) to
   install a compatible CUDA build, check model assets, and train the acoustic
   detector from a labeled manifest.
2. Follow the [batch evaluation guide](docs/evaluation.md) to extract features
   from prepared audio and run E0 on a new machine. Existing feature caches
   can be analyzed on CPU without loading a model.
3. Run `python -m unittest discover -s tests -v` to check the E0 software path
   with synthetic features. A passing test does not validate the published
   accuracy figures or your CUDA/model installation.

The source release does not include the paper benchmark's audio, checkpoints,
or feature caches. Reproducing the reported numbers requires the original
experiment assets and manifests.

## Environment and model assets

The main entry points target Linux with CUDA. The training environment recorded in the experiment snapshot used PyTorch 2.3.1 and NumPy 1.26.4. Install matching versions of PyTorch and torchaudio, FFmpeg, and the dependencies listed in [requirements.txt](requirements.txt). The speech regeneration experiments also require the environments specified by their upstream implementations.

- **Acoustic models.** Place the official VoiceMark source and weights in `assets/VoiceMark/`, or set `ADWM_VOICEMARK_DIR` to the absolute path of that directory. It must contain `infer.py`, `models.py`, `voicemark.pth`, and the SpeechTokenizer configuration and checkpoint expected by VoiceMark. [VoiceMark source and model files](https://huggingface.co/spaces/haiyunli/VoiceMark/tree/main).
- **Duration models.** Place `llm.pt`, `flow.pt`, `hift.pt`, `spk_embeddings.pt`, `campplus.onnx`, and `speech_tokenizer_v1.onnx` in `assets/models/tts/`. Place `duration_detector.pt` in `assets/models/duration_detector/`. Copy each YAML configuration into its corresponding model directory. Set `ADWM_TTS_DIR` and `ADWM_DURATION_DIR` to use other locations. [DuraMark](https://github.com/DuraMark/DuraMark) · [Model configurations](configs).
- **Fine-tuned acoustic detector.** Pass the jointly fine-tuned detector state dictionary to `--res-detector`. The original experiments stored these checkpoints in `exp20260907/checkpoints/dets_pres/`. To train a detector, initialize the first stage with the official VoiceMark weights, then pass the resulting detector checkpoint to the second stage using `--init_detector`. The training manifest is a JSON array with an `audio` path and an eight-bit `P` string for each item. Use absolute audio paths. For the second stage, supply the directory of unwatermarked WAV files with `--neg_dir`.
- **Batch evaluation.** Feature extraction accepts a JSONL manifest with `sample_id`, `audio`, and `transcript` fields. Evaluation reads the reference payload after feature extraction. The E0 feature runner and analyzer accept input and output paths on the command line. Other archived regeneration and analysis scripts may still require their original path settings. See the [batch evaluation guide](docs/evaluation.md) for inputs and expected outputs.

## Recover a payload from one recording

Use a text file containing the Mandarin transcript of the recording.

```bash
python core/recover.py --audio input.wav --transcript "$(cat transcript.txt)" \
  --res-detector /path/to/det_dual_seed0_up3200.pt --device cuda:0
```

The command returns a JSON object. The `payload` field holds an eight-bit string on acceptance or `null` on abstention. The `branch` field records the outcome as `acoustic`, `duration`, or `abstain`. You can omit the transcript to use acoustic recovery alone. Establishing source attribution requires a separate mechanism that links the recovered payload to a registered source.

## Code provenance

The project scripts are based on the v7 experiment snapshot. The repository includes the DuraMark implementation used in those experiments, with changes for modulo-4 duration coding and duration extraction. VoiceMark, SpeechTokenizer, CosyVoice, F5-TTS, FreeVC, and Amphion/MaskGCT are available from their respective upstream projects. Obtain model assets and speech datasets from their original sources. [DuraMark license](third_party/DuraMark/LICENSE).

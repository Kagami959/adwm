# Speech Watermark Recovery under Unknown Regeneration Paths

ADWM 在音节时长与声学残差中写入同一个 8 位载荷。接收端对声学候选做 CRC-8 和水印存在性检查，再尝试时长候选。论文演示音频见 [项目页面](https://kagami959.github.io/adwm/)。

## 关键代码

| 环节 | 入口 | 实现 |
| --- | --- | --- |
| 时长嵌入 | [core/duramark_noref_embed.py](core/duramark_noref_embed.py) | 调用 DuraMark 合成语音。按音节循环写 8 位载荷，在时长 token 采样前筛去不满足 `duration % 4 == 2 * bit` 的候选。掩码位于 [llm.py](third_party/DuraMark/duramark/tts/llm/llm.py)。 |
| 声学嵌入 | [core/serial_embed.py](core/serial_embed.py) | 把载荷拼为 `CRC8(P) + P`，以 4 个 4 位组调用 VoiceMark。RVQ 第一层保留，水印更新作用于后续层。 |
| 候选提取 | [core/extract_features.py](core/extract_features.py) | 声学端预测四组消息和帧级存在分数，对 logits 逐帧取 sigmoid 后求均值。时长端用中文转写对齐音节，计算时长到两组模 4 帧数的距离差。 |
| 两阶段训练 | [core/train_detector.py](core/train_detector.py) · [core/train_detector_presence.py](core/train_detector_presence.py) | 先训练消息分类，再联合训练消息与存在性。负样本只参与存在性损失。联合微调的默认值为 `lambda_pres=0.5` 和 `neg_prob=0.5`。 |
| 接收端 | [core/receiver.py](core/receiver.py) · [core/recover.py](core/recover.py) | 声学候选须通过 CRC 且 presence 严格大于 0.73。时长回退要求至少 8 个音节，按位置累加极性分数，且平均绝对极性严格大于 0.30。两路均未通过时返回 `abstain`。 |
| 论文评测 | [experiments/e0_analysis.py](experiments/e0_analysis.py) · [experiments/wf_train_ablate.py](experiments/wf_train_ablate.py) | 保留候选选择对照、分支和误接受分析，以及冻结部分检测器参数的消融训练。 |

## 环境和模型

主要入口按 Linux/CUDA 整理。安装同版本的 PyTorch 和 torchaudio，以及 FFmpeg 和 [requirements.txt](requirements.txt) 中的依赖。原快照记录的核心训练组合使用 PyTorch 2.3.1、NumPy 1.26.4，生成式模型评测需要各上游项目对应的环境。

- 将官方 [VoiceMark 源码和权重](https://huggingface.co/spaces/haiyunli/VoiceMark/tree/main) 放到 `assets/VoiceMark/`，或设置绝对路径 `ADWM_VOICEMARK_DIR`。目录需包含 `infer.py`、`models.py`、`voicemark.pth`，以及 VoiceMark 所需的 SpeechTokenizer 配置和权重。
- 将 [DuraMark](https://github.com/DuraMark/DuraMark) 的时长 TTS 权重 `llm.pt`、`flow.pt`、`hift.pt`、`spk_embeddings.pt` 以及前端使用的 `campplus.onnx`、`speech_tokenizer_v1.onnx` 放到 `assets/models/tts/`。将 `duration_detector.pt` 放到 `assets/models/duration_detector/`，并将 [configs](configs) 中对应的 YAML 放到各自目录。可用 `ADWM_TTS_DIR` 和 `ADWM_DURATION_DIR` 指定位置。
- 用 `--res-detector` 指定本实验联合微调的检测器 state dict。若已有旧实验文件，原目录为 `exp20260907/checkpoints/dets_pres/`。该权重也可通过上表两阶段训练复建。第一阶段默认从官方 VoiceMark 初始化，第二阶段用第一阶段的检测器作为 `--init_detector`。训练清单是 JSON 数组，每项包含 `audio` 与 8 位 `P`，建议使用音频绝对路径。第二阶段另用 `--neg_dir` 指定未标记 WAV 的目录。
- 批量特征提取接受含 `sample_id`、`audio`、`transcript` 的 JSONL，载荷真值只在评测阶段读取。论文快照的再生成和评测脚本仍使用原 Linux 实验目录布局，需要按实际文件位置配置路径。论文指标的复现还依赖相应的训练、验证和测试语料及清单。

## 单条音频恢复

```bash
python core/recover.py --audio input.wav --transcript '音频对应的转写' \
  --res-detector /path/to/det_dual_seed0_up3200.pt --device cuda:0
```

输出 JSON 中的 `payload` 是 8 位字符串或 `null`，`branch` 是 `acoustic`、`duration` 或 `abstain`。缺少转写时，声学候选仍可独立接受。

## 代码来源

项目脚本来自论文 v7 的实验备份。仓库包含带 mod-4 改动的 DuraMark 实验版本，许可见 [DuraMark LICENSE](third_party/DuraMark/LICENSE)。VoiceMark、SpeechTokenizer 和论文评测用的 CosyVoice、F5-TTS、FreeVC、Amphion/MaskGCT 来自相应上游。码本、模型检查点和语音语料通过各自来源获取。这里的接收端返回载荷及选择分支，来源归因仍依赖外部的身份与注册机制。

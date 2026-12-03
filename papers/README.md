# Reference papers

The PDFs are git-ignored (arXiv and IEEE licences do not allow redistribution). This index
is tracked, and the loop at the bottom downloads the open-access ones again. Fetched
14 Nov 2026.

| File | Paper | Why it is here |
|---|---|---|
| `vits-kim-2021-arxiv-2106.06103.pdf` | Kim, Kong, Son, "Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech", ICML 2021 | The model Piper trains. Loss terms, the stochastic duration predictor (`use_sdp`), the 45x weight on the Mel L1 term |
| `hifigan-kong-2020-arxiv-2010.05646.pdf` | Kong, Kim, Bae, "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis", NeurIPS 2020 | Piper's decoder and its multi-period discriminator, feature-matching loss |
| `univnet-jang-2021-arxiv-2106.07889.pdf` | Jang et al., "UnivNet: A Neural Vocoder with Multi-Resolution Spectrogram Discriminators for High-Fidelity Waveform Generation", Interspeech 2021 | The multi-resolution discriminator behind Piper's `use_mrd` option (tried on other readers and not used, see What did not help in the main README) |
| `cml-tts-oliveira-2023-arxiv-2306.10097.pdf` | Oliveira et al., "CML-TTS: A Multilingual Dataset for Speech Synthesis in Low-Resource Languages", TSD 2023 | The challenge's core data: how the Dutch part was cut from LibriVox and MLS, the similarity column, the 24 kHz format |
| `mls-pratap-2020-arxiv-2012.03411.pdf` | Pratap et al., "MLS: A Large-Scale Multilingual Dataset for Speech Research", Interspeech 2020 | Source of the CML-TTS segments and of the `nl_NL-mls` baseline voice |
| `utmos-saeki-2022-arxiv-2204.02152.pdf` | Saeki et al., "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022", Interspeech 2022 | The naturalness predictor used for clip selection, `val_mos` and the score tables. Trained mostly on English listening tests |
| `grainspeech-liang-gao-2026-arxiv-2609.18856.pdf` | Liang and Gao, "GrainSpeech: Less Context, More Detail for Compact Speech Synthesis", arXiv 2609.18856, Sep 2026 | Candidate ideas from Chang Gao's lab. Source of the Mel-GVar loss (Eq. 2, Sec. 2.3) ported to Piper in `patches/` |
| `gvar-abrahamyan-2022-arxiv-2202.00997.pdf` | Abrahamyan et al., "Gradient Variance Loss for Structure-Enhanced Image Super-Resolution", ICASSP 2022 | The image loss that Mel-GVar adapts (Sobel gradients, non-overlapping patches, L2) |
| `speedyspeech-vainer-2020-arxiv-2008.03802.pdf` | Vainer and Dušek, "SpeedySpeech: Efficient Neural Speech Synthesis", Interspeech 2020 | The SSIM spectrogram loss that GrainSpeech uses next to L1 |
| `efficientspeech-atienza-2023-arxiv-2305.13905.pdf` | Atienza, "EfficientSpeech: An On-Device Text to Speech Model", ICASSP 2023 | The small baseline (ES-Tiny) that Mel-GVar lifted from 3.591 to 3.945 UTMOS in the GrainSpeech paper |
| not downloaded | de Beer and Gao, "SlimTTS: Parameter- and Compute-Efficient Neural Text-to-Speech Synthesis for Real-Time Inference", ISCAS 2026, pp. 4588-4592, doi 10.1109/iscas66217.2026.11561979 | Same lab. EfficientSpeech plus a slimmed HiFi-GAN: 1.2M to 562k parameters, 3.24 to 0.92 GFLOP per second of audio. Behind the publisher's login (IEEE Xplore) |

Mel-GVar as used here, from the GrainSpeech paper and its Apache-2.0 code
(github.com/lab-emi/GrainSpeech, `grainspeech/model_l1_ssim_gvar.py`): for each axis d
(time, frequency), G_d is the first difference of the log-Mel spectrogram along d,
S_d = log(local variance of G_d over an 11 x 5 time-by-frequency window, stride 1, + 1e-6),
and the loss is the mean absolute difference between S_d of the prediction and S_d of the
reference, averaged over the two axes. The paper's Mel objective is L1 + SSIM + 0.5 x
Mel-GVar. Its ablation on LJSpeech: L1 only 3.798 UTMOS, L1 + SSIM 3.923, the original
image GVar 2.769, full objective 4.086.

```sh
# run from the repository root
for p in 2106.06103:vits-kim-2021 2010.05646:hifigan-kong-2020 2106.07889:univnet-jang-2021 \
         2306.10097:cml-tts-oliveira-2023 2012.03411:mls-pratap-2020 2204.02152:utmos-saeki-2022 \
         2609.18856:grainspeech-liang-gao-2026 2202.00997:gvar-abrahamyan-2022 \
         2008.03802:speedyspeech-vainer-2020 2305.13905:efficientspeech-atienza-2023; do
  curl -L -o "papers/${p#*:}-arxiv-${p%%:*}.pdf" "https://arxiv.org/pdf/${p%%:*}"; sleep 3
done
```

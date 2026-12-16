
# [SignCL: Improving Gloss-free Sign Language Translation by Reducing Representation Density (NeurIPS'24)](https://arxiv.org/abs/2405.14312)

## Overview
`SignCL` is a PyTorch module designed to enhance sign language translation models by encouraging the learning of more discriminative feature representations. It brings the visual representations of sign gestures with identical semantics closer together while pushing those with different semantics farther apart through contrastive learning. This module can be integrated into both the pretraining and finetuning stages of a sign language translation model. Experiments demonstrate that `SignCL` can significantly reduce representation density and improve performance across various translation frameworks.

<figure>
  <img src="images/Density.png" width="95%">
  <!-- <figcaption>
    The GFSLT-VLP model incorrectly translates “钢琴” (piano) as “电脑” (laptop) due to their representations being too close to others. `SignCL` effectively separates the representations of “电脑” (laptop) and “钢琴” (piano) in the feature space, enabling the accurate translation of “钢琴” (piano).
  </figcaption> -->
</figure>

## Representation Density and Performance Drop
We consistently observed a negative
relationship between representation density and performance. Specifically, an increase in the representation density <span style="color:blue;">(+26%)</span> can result in a
performance drop <span style="color:red;">(-39%)</span> in BLEU score.

<details>
  <summary>Click to see figure!</summary>
<figure>
  <img src="images/Density2SLT.png" width="95%">
</figure>
</details>



## Installation

To use `SignCL`, ensure you have the following dependencies installed:

- Python 3.x
- PyTorch
- torchvision (optional, for dataset handling)
- Other standard libraries (e.g., random, numpy)
- conda env: conda create -n SignCL-opt-38 python=3.8 -y
## Checkpoints
Checkpoints can be found in [here](https://drive.google.com/drive/folders/1JdxKylEmoaRpyqCYtb92cYgr2eDbiGJG?usp=sharing)

## Usage
Here's a step-by-step guide to integrating SignCL into your sign language translation model.
```bash
0. cl_criterion = SignCL()
1. frames_feature = model.encoder(src_input)
2. margin = min(20, max(10, int(num_frames // text_length * 2.3)))
3. cl_loss = cl_criterion(frames_feature, margin=margin)
4. total_loss = lambda_ * cl_loss + original_loss
```

### A. Usage example in your framework:

<details>
  <summary>Click to expand!</summary>

```python
import torch
import torch.nn as nn
import torch.optim as optim
from sign_cl import SignCL

# Define the Contrastive Loss Criterion
cl_criterion = SignCL(max_distance=32.0, pos_samples=2, neg_samples=4)

# Assume you have a model, data loader, and other necessary components
model = YourSignLanguageModel()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Example training loop
for epoch in range(num_epochs):
    for batch in data_loader:
        src_input, text_input = batch['src'], batch['text']

        # Forward pass
        frames_feature = model.encoder(src_input)
        num_frames = frames_feature.size(1)
        text_length = len(text_input)  # Assuming text_input is the corresponding text
        margin = min(20, max(10, int(num_frames // text_length * 2.3))*2)

        cl_loss = cl_criterion(frames_feature, margin=margin)
        original_loss = ...  # Compute your original loss here
        lambda_ = 0.01  # Weight for the contrastive loss, adjust as necessary
        total_loss = lambda_ * cl_loss + original_loss

        # Backward pass and optimization
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss.item()}")
```

</details>


### B. Usage example for GFSLT-VLP:
This example code was modified from [GFSLT-VLP GitHub](https://github.com/zhoubenjia/GFSLT-VLP). Please refer to their homepage to set up the environment and dataset.
- To download the "pretrained_models" in GFSLT-VLP GitHub, Ensure that the filenames match those in the configuration. This file is too large to upload to GitHub, so I’ve saved it on the server.
- `--decoder-type LLMD` uses `MBart_trimmed/LLMD_config.json`: a 3-layer encoder (8 heads, same as the pretrained visual encoder `mytran`) plus the 12-layer mBART decoder. The finetune model has about 264M parameters, matching the authors' log in `out/0630_GF_SignCL/log.txt`. Do not point LLMD at the 12-layer `config.json`: that stacks 9 text-only mBART layers on the 3 pretrained visual layers and Phoenix dev BLEU-4 stalls around 6.
- Inference-only neighbor-word bias follows the same eval loop as SignCL: each step loads one batch of unseen RGB videos (`--batch-size`, usually 2), then the next batch. `--stream-bias` computes MediaPipe keypoints, the 128-d stream vector, and neighbor German words only for the videos in that batch, then adds `--stream-bias-bonus` (default `1.0`) to those token scores during beam search. The RGB encoder and the training loss stay the same. A video that has already been seen is reused from `out/stream_neighbor_bias/seen/`. Compare BLEU-4 by running one-GPU `--eval` twice on the same checkpoint, with and without `--stream-bias`. Leave the flag off during the 200 training epochs so best-checkpoint selection does not include the bonus. `--eval-split test` scores only the test set. `--stream-bias-oracle` keeps a neighbor word only when that word is already in the reference; it peeks at the answer, so it is a diagnosis, not a usable system.
- Same checkpoint `out/dsl_LLMD_bs8/best_checkpoint.pth`, test BLEU-4: no bonus 21.22; all neighbor words at bonus 1.0 → 20.67; oracle (only words that are in the reference) at bonus 1.0 → 22.05; original word list at bonus 0.2 → 21.29. Of 6727 suggested words from the orth library, 14.7% appear in that sentence's reference (numbers 6.3%, place names 14.1%, weather words 20.2%). The bonus can help when the word is right; the drop comes from a mostly wrong word list plus a bonus large enough to steal the beam.
- Swapping the retrieval library to `gfslt_stream_vectors_translation.npz` and encoding the test videos with `triplet_frame_stream_slot_knn_translation_last.pt` does not raise that rate: 7089 suggested words, 13.0% in the reference (numbers 5.0%, place names 12.9%, weather words 20.5%). The old orth neighbor cache stays in `out/stream_neighbor_bias/seen/`; the translation neighbors are in `seen_translation/`. `--stream-bias` still reads `seen/` first, so it will not pick up the translation lists unless that cache is moved aside.
- Where the stream vector fails in this setup: on the orth neighbors, 41.3% of the reference's translation-slot words appear in the 8 neighbors, against 26.6% for 8 random training sentences. The translation library is lower, at 37.3%. Place and number stay near that chance level (place 28.6% vs 15.6% chance, number 22.0% vs 16.7%). Keeping only lexicon slot words among the suggestions raises precision from 14.7% to 15.5%. The vector finds a similar forecast; copying the neighbors' German words into beam search still adds the wrong place and number.
- Class confirmation (`--stream-bias-class`): a weather or direction class is used only when at least 5 of 8 orth neighbors contain it. On the test set that vote is right 51.8% of the time (160/309), against 14.6% for 8 random training sentences; 404/642 sentences get no vote. The beam search then adds 0.2 only when a token of that class is already in the model's top 5. Test BLEU-4 is 21.18, against 21.22 with no bonus, and 25/642 sentences change. Place names and numbers are not boosted.
- Extending the same 5-of-8 vote to other slots: time 51.1% (176 votes) and degree 50.0% (76 votes) are usable; place has 3 votes, number 0/7 correct, verb 1/6, frame 4/12. Adding time and degree (`--stream-bias-class-extra`) changes 5 more sentences and test BLEU-4 falls to 21.16. The extra classes do not raise the score.
- Two finetune experiments use the frozen translation stream vectors, not the gloss file. `--stream-topic` adds the same 128-d summary to every frame through a gate that starts at 0, and appends that gated vector so mBART cross-attention can read it. SignCL still uses the ResNet frame features from before this addition. `--stream-sent` averages those pre-topic frame features and applies a small (0.01) margin loss toward translation-slot neighbors. Scripts: `examples/GFSLT-VLP/run_exp_topic.sh` (GPU 0-3), `run_exp_sent.sh` (GPU 4-7), and after both finish `run_exp_both.sh` (GPU 0-3).
- CSL-Daily labels are kept unchanged. `datasets.py` treats a path containing `CSL-Daily` as this dataset: the translation text is `char` with spaces removed, and each frame path is `img_path/name/000000.jpg`. Phoenix-2014T still reads `text` and the original `imgs_path`.
- Phoenix results so far (BLEU-4, single-GPU full eval with `--eval`): LLMD (3-layer encoder + 12-layer decoder), 8 GPUs × batch 2, lr 0.01 → dev 15.72 / test 16.33. sacreBLEU and NLTK corpus BLEU give the same number, so the gap to the paper (~21–22) is real. With `--decoder-type LD` (3+3 layers, loads the pretrained VLP text decoder, as in the GFSLT-VLP paper), dev BLEU-4 is already 8.1 after 2 epochs vs 0.01 for LLMD, so use LD to reproduce the paper on Phoenix.
- Phoenix test set, best checkpoint, single GPU, `python tools/score_slt.py out/<run>/tmp_pres.txt out/<run>/tmp_refs.txt` (BLEU-1/2/3/4, ROUGE-L):
  - `dsl_LLMD_bs8` (LLMD, 4 GPUs × batch 2, lr 0.01): 43.99 / 33.19 / 26.02 / 21.22, ROUGE-L 43.92 (dev BLEU-4 21.44)
  - `dsl_LD_bs8` (LD, same settings): 41.72 / 31.10 / 24.22 / 19.79, ROUGE-L 41.31 (dev BLEU-4 20.69)
  - These match the paper's GFSLT-VLP baseline row (42.13 / 32.04 / 25.62 / 21.25, ROUGE-L 42.97), not "+ SignCL into Finetuning" (48.56 / 35.04 / 27.73 / 22.16, ROUGE-L 48.17): those runs used the old finetune loss. The paper uses `L = 0.01 * L_SignCL + L_MLE` from epoch 0. The old script skipped SignCL for 70 epochs and then used `0.06 * cl_decay`, with `cl_decay` halved every 10 epochs unless dev BLEU-4 rose by more than 2. By the best epoch the SignCL term was about `1e-5` and did not move the score off the baseline.
- `train_dsl_SignCL.py` now uses `tgt_loss + 0.01 * cl_loss` on every epoch. The 70-epoch skip and the decay update are removed. CSL finetune (`train_csl_SignCL.py`) is unchanged.
- Phoenix finetune logs to the personal W&B account: `train_dsl_SignCL.py` calls `wandb.init(entity='swr0311', project='SignCL-opt-dsl-SLT', group=<output dir name>, name='rank0')`. The page is `https://wandb.ai/swr0311/SignCL-opt-dsl-SLT`. Both `train_vlp_SignCL.py` and `train_dsl_SignCL.py` create one run per process and put them in the same group, named `rank0`, `rank1`, and so on (`utils.launch_rank()`). In the W&B runs table, group by that name to fold the lines. A run already started keeps the old logging behavior until training is stopped and started again.
To execute, use the following command:

```sh
bash examples/scripts.sh
```

This script will execute the training and evaluation process, demonstrating how to integrate the `SignCL` loss function into the GFSLT-VLP framework. We also included our self-reproduced `results` and `log.txt` on the CSL-Daily dataset (see [link](examples/GFSLT-VLP/out/0630_GF_SignCL)).

<details>
  <summary>Click to expand results!</summary>
<figure>
  <img src="images/maintable.png" width="95%">
  <figcaption>Table 1: Enhancing GFSLT-VLP by reducing representation density on CSL-Daily test set.</figcaption>
</figure>

</details>

## Citation

Note if you find this code work for your research, please cite the following paper:

```bibtex
@inproceedings{ye2024improving,
  title={Improving Gloss-free Sign Language Translation by Reducing Representation Density},
  author={Ye, Jinhui and Wang, Xing and Jiao, Wenxiang and Liang, Junwei and Xiong, Hui},
  journal={NeurIPS},
  year={2024}
}
```

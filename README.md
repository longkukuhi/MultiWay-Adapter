# MultiWay-Adapter

MultiWay-Adapter adapts a BEiT-3 vision-language encoder for image-to-text and text-to-image retrieval. The adapter learns task-specific features while an alignment enhancer helps match the two modalities. This repository includes the model, retrieval dataset preparation code and fine-tuning entry point. [Paper](https://arxiv.org/abs/2309.01516).

## Contact

I completed my PhD at the University of Glasgow and have since left the university. I no longer receive email at my Glasgow address. If you have questions about this work, please email me at <longkukuhi@gmail.com>.

— Zijun Long

## Prepare an experiment

1. Use a CUDA PyTorch 1.x environment for the included training code and install the [dependencies](requirements.txt). Install `wandb` if you use `--enable_wandb`.
2. Download a [BEiT-3 retrieval initialization checkpoint](https://github.com/microsoft/unilm/tree/master/beit3#pretrained-models). The repository includes [beit3.spm](beit3.spm), the tokenizer used to encode the captions.
3. Put the benchmark images and the corresponding Karpathy annotations under the data root. Build the split indexes with `RetrievalDataset.make_coco_dataset_index` or `make_flickr30k_dataset_index` in [datasets.py](datasets.py). The COCO builder reads `dataset_coco.json` and creates `coco_retrieval.{train,val,test}.jsonl`. The Flickr30k builder writes `flickr30k.{train,val,test}.jsonl`.

```bash
python -m pip install -r requirements.txt
```

For example, generate the COCO indexes from the repository root after extracting the images and annotations:

```python
from datasets import RetrievalDataset
from transformers import XLMRobertaTokenizer

tokenizer = XLMRobertaTokenizer("beit3.spm")
RetrievalDataset.make_coco_dataset_index("/path/to/coco", tokenizer)
```

## Fine-tune for retrieval

This example uses the registered BEiT-3 Large retrieval model at 384 pixels with a 1024-dimensional encoder. The checkpoint loader can interpolate the positional embeddings when starting from the 224-pixel initialization. Set the dataset and weight paths before running on CUDA.

```bash
torchrun --standalone --nproc_per_node=1 run_beit3_finetuning.py \
  --model beit3_large_patch16_384 --input_size 384 --d_model 1024 \
  --task coco_retrieval --data_path /path/to/coco --sentencepiece_model beit3.spm \
  --finetune /path/to/beit3_large_itc_patch16_224.pth \
  --output_dir runs/coco --log_dir logs/coco --batch_size 128 \
  --layer_decay 0.65 --lr 2e-4 --epochs 30 --warmup_epochs 3 \
  --drop_path 0.2 --weight_decay 0.05 --save_ckpt_freq 1 --num_max_bpe_tokens 64 \
  --ffn_adapt --ffn_mode both --ffn_num 64 --ffn_adapter_scalar 0.6 --ffn_enhance
```

Use a compatible `torchrun` launcher from your PyTorch installation. Increase `--nproc_per_node` for a multi-GPU run. `--batch_size` applies per process. For Flickr30k, select `--task flickr30k` and its prepared data directory.

`--ffn_adapt` enables the adapters, `--ffn_num` sets the bottleneck dimension and `--ffn_enhance` enables the alignment enhancer. The runner creates experiment subdirectories under the output and log directories. Training selects the best checkpoint on the validation split. For a trained checkpoint, evaluate the test split using the same model and adapter settings, supply its path to `--finetune` and add `--eval`. [Training and evaluation code](run_beit3_finetuning.py).

Native PyTorch training updates once more at the end of an epoch when fewer than `--update_freq` microbatches remain. With `--enable_deepspeed`, choose an accumulation frequency that divides the number of training batches per process.

For new adapter runs, `--ffn_mode vision` and `--ffn_mode text` select the corresponding input. Checkpoints from earlier releases retain their original modality routing when loaded with their original flags.

## Citation


```bibtex
@article{long2023multiway,
  title={MultiWay-Adapater: Adapting large-scale multi-modal models for scalable image-text retrieval},
  author={Long, Zijun and Killick, George and McCreadie, Richard and Camarasa, Gerardo Aragon},
  journal={arXiv preprint arXiv:2309.01516},
  year={2023}
}
```


## Acknowledgments

This repository is built using the [BEiT-3](https://github.com/microsoft/unilm/tree/master/beit3) repository and the [timm](https://github.com/rwightman/pytorch-image-models) library.

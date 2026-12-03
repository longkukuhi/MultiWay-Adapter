"""Regression tests for retrieval split selection and distributed recall."""

import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

import torch
from torch.utils.data import DistributedSampler

import datasets
from engine_for_finetuning import RetrievalHandler, train_one_epoch
from utils import NativeScalerWithGradNormCount


class RetrievalTests(unittest.TestCase):
    def test_training_and_evaluation_open_separate_splits(self):
        args = SimpleNamespace(task="coco_retrieval")
        with patch.object(datasets, "create_dataset_by_split") as build:
            datasets.create_downstream_dataset(args)
            self.assertEqual(build.call_args_list, [
                call(args, split="train", is_train=True),
                call(args, split="val", is_train=False),
            ])
            build.reset_mock()
            datasets.create_downstream_dataset(args, is_eval=True)
            build.assert_called_once_with(args, split="test", is_train=False)

    def test_sharded_recall_matches_complete_gallery_with_padding(self):
        image_ids = torch.tensor([0, 0, 1, 1, 2, 3, 3])
        images = torch.eye(4)[image_ids]
        texts = torch.tensor([
            [.10, .20, .90, .30], [.95, .12, .10, .20], [.10, .90, .35, .20],
            [.85, .30, .10, .20], [.10, .14, .30, .93], [.80, .20, .10, .25],
            [.20, .35, .10, .85],
        ])
        features = (images, texts, image_ids)

        def evaluate(rows, sampler):
            handler = RetrievalHandler()
            loader = SimpleNamespace(sampler=sampler, dataset=image_ids)
            handler.before_eval(None, loader)
            handler.image_feats = [images[rows]]
            handler.text_feats = [texts[rows]]
            handler.image_ids = [image_ids[rows]]
            return handler.after_eval()[0]

        full_gallery = evaluate(list(range(len(image_ids))), None)
        samplers = [DistributedSampler(image_ids, 2, rank, shuffle=False) for rank in (0, 1)]
        # Supply the tensors produced by the other rank, including its padding row.
        remote_shards = iter(tensor[list(samplers[1])] for tensor in features)

        def gather(shards, local):
            shards[0].copy_(local)
            shards[1].copy_(next(remote_shards))

        with patch("utils.get_world_size", return_value=2), patch("torch.distributed.all_gather", gather):
            self.assertEqual(evaluate(list(samplers[0]), samplers[0]), full_gallery)
        self.assertAlmostEqual(full_gallery["ir_r1"], 100 * 3 / 7, places=4)
        self.assertEqual(full_gallery["tr_r1"], 50)

    def test_tied_scores_match_dense_topk_across_chunks(self):
        # Integer-valued features produce exact ties on each side of a cutoff.
        rng = torch.Generator().manual_seed(11)
        images = torch.randint(0, 3, (13, 4), generator=rng).float()
        texts = torch.randint(0, 3, (21, 4), generator=rng).float()
        iids = torch.arange(len(images))
        tiids = torch.arange(len(texts)) % len(images)
        scores = images @ texts.T
        for reverse in (False, True):
            queries, gallery = (texts, images) if reverse else (images, texts)
            targets, ids = (tiids, iids) if reverse else (iids, tiids)
            recalls = RetrievalHandler._recalls(
                queries, gallery, targets, ids, transpose=reverse,
                max_score_elements=2 * len(gallery),
            )
            for k, recall in zip((1, 5, 10), recalls):
                ranked = scores.topk(k, dim=0 if reverse else 1).indices
                if reverse:
                    ranked = ranked.T
                expected = (ids[ranked] == targets[:, None]).any(1).float().mean()
                self.assertEqual(recall.item(), expected.item())

    def test_last_accumulation_group_updates_with_its_own_mean(self):
        class Handler:
            def train_batch(self, model, x):
                return {"loss": model(x).sum()}

        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.weight)
        optimizer = torch.optim.SGD([{"params": model.parameters(), "lr_scale": 1}], lr=1)
        data = [{"x": torch.tensor([[float(x)]])} for x in (1, 3, 5)]
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            train_one_epoch(model, data, optimizer, torch.device("cpu"), Handler(), 0, 0,
                            [1., .5], NativeScalerWithGradNormCount(), max_norm=None,
                            update_freq=2)
        self.assertEqual(step.call_count, 2)
        # First update uses mean(1,3) at lr 1. Tail uses mean(5) at lr 0.5.
        self.assertEqual(model.weight.item(), -4.5)


if __name__ == "__main__":
    unittest.main()

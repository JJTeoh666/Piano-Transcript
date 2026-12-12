"""Real optimizer and loss checks for microbatch accumulation and soft event BCE."""

import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from piano_ml.learned_thresholds import PitchFiveScoreThresholds
from piano_ml.model import V123_ARCHITECTURE
from piano_ml.policies import default_event_policy, normalize_event_policy
from piano_ml.training import train_epoch, training_loss, training_loss_components


class ToyPiano(nn.Module):
    architecture = V123_ARCHITECTURE

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.linspace(-.6, .4, 7))
        self.scale = nn.Parameter(torch.tensor(.2))
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        return {head: (self.bias[index] + self.scale * wave[:, :1, None]).expand(-1, 5, width)
                for index, (head, width) in enumerate((('frame', 88), ('onset', 88), ('offset', 88),
                    ('velocity', 88), ('pedal', 1), ('pedal_onset', 1), ('pedal_offset', 1)))}


class GradientAccumulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def batches(sizes=(3, 1, 2)):
        model = ToyPiano()
        batches = []
        first = 0
        for size in sizes:
            wave = torch.arange(first, first + size, dtype=torch.float32)[:, None] / 7
            targets = {head: torch.zeros_like(value) for head, value in model(wave).items()}
            for head in ('frame', 'onset', 'offset'):
                targets[head][:, 1:4, 20] = torch.tensor([.25, .75, .25]) if head != 'frame' else 1
            targets['velocity'][:, 1:4, 20] = .6
            targets['pedal'][:, 1:4] = 1
            targets['pedal_onset'][:, 1:3] = 1
            targets['pedal_offset'][:, 3:5] = 1
            batches.append((wave, targets))
            first += size
        return batches

    @staticmethod
    def manual_epoch(model, batches, optimizer, steps, learn_thresholds=True):
        losses = []
        for index in range(0, len(batches), steps):
            group = batches[index:index + steps]
            optimizer.zero_grad(set_to_none=True)
            combined = 0
            for wave, target in group:
                output = model(wave)
                loss = training_loss(output, target, offset_loss_weight=1, release_loss_weight=.25,
                                     event_target_mode='triangular')
                if learn_thresholds:
                    loss = loss + .4 * model.threshold_module.loss(output, target)
                losses.append(float(loss.detach()))
                combined = combined + loss * len(wave) / sum(len(item[0]) for item in group)
            combined.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        return sum(losses) / len(losses)

    def test_unequal_batches_partial_group_match_weighted_gradients_and_update_count(self):
        model = ToyPiano()
        reference = copy.deepcopy(model)
        batches = self.batches()
        optimizer = torch.optim.SGD(model.parameters(), lr=.03)
        expected = self.manual_epoch(reference, batches, torch.optim.SGD(reference.parameters(), lr=.03), 2)
        with patch('piano_ml.training.nn.utils.clip_grad_norm_', wraps=nn.utils.clip_grad_norm_) as clip, \
                patch.object(optimizer, 'step', wraps=optimizer.step) as update, \
                patch.object(optimizer, 'zero_grad', wraps=optimizer.zero_grad) as clear:
            metrics, threshold = train_epoch(model, batches, optimizer, torch.device('cpu'),
                accumulation_steps=2, offset_loss_weight=1, release_loss_weight=.25,
                threshold_loss_weight=.4, event_target_mode='triangular')
        for actual, target in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, target)
        self.assertEqual((clip.call_count, update.call_count, clear.call_count), (2, 2, 2))
        self.assertEqual((metrics['microbatches'], metrics['samples'], metrics['optimizer_steps']), (3, 6, 2))
        self.assertAlmostEqual(metrics['total_loss'], expected, places=6)
        self.assertAlmostEqual(sum(metrics['loss_components'].values()), metrics['total_loss'], places=6)
        self.assertAlmostEqual(metrics['loss_components']['threshold'], .4 * threshold, places=6)
        self.assertTrue(all(not isinstance(value, torch.Tensor) for value in metrics['loss_components'].values()))

    def test_single_step_and_frozen_thresholds_preserve_updates(self):
        model = ToyPiano()
        model.threshold_module.requires_grad_(False)
        reference = copy.deepcopy(model)
        batches = self.batches((2, 1))
        expected = self.manual_epoch(reference, batches, torch.optim.SGD(reference.parameters(), lr=.03), 1, False)
        metrics, threshold = train_epoch(model, batches, torch.optim.SGD(model.parameters(), lr=.03),
            torch.device('cpu'), accumulation_steps=1, train_thresholds=False,
            offset_loss_weight=1, release_loss_weight=.25, event_target_mode='triangular')
        for actual, target in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, target)
        self.assertEqual(metrics['optimizer_steps'], 2)
        self.assertEqual(threshold, 0)
        self.assertIsNone(model.threshold_module.raw.grad)
        self.assertAlmostEqual(metrics['total_loss'], expected, places=6)

    def test_soft_event_bce_formula_and_stationary_point(self):
        _, targets = self.batches((1,))[0]
        outputs = {head: torch.zeros_like(value, requires_grad=True) for head, value in targets.items()}
        parts = training_loss_components(outputs, targets, event_weight=10, offset_loss_weight=1,
                                         event_target_mode='triangular')
        for head in ('onset', 'offset'):
            expected = (F.binary_cross_entropy_with_logits(outputs[head], targets[head], reduction='none') *
                        (1 + 9 * targets[head])).mean()
            torch.testing.assert_close(parts[head], expected)
        for head in ('onset', 'offset'):
            targets[head] = torch.full_like(targets[head], .25)
            outputs[head] = torch.full_like(targets[head], float(torch.logit(torch.tensor(.25))), requires_grad=True)
        parts = training_loss_components(outputs, targets, event_target_mode='triangular')
        (parts['onset'] + parts['offset']).backward()
        for head in ('onset', 'offset'):
            torch.testing.assert_close(outputs[head].grad, torch.zeros_like(outputs[head]), atol=1e-8, rtol=0)

    def test_empty_events_keep_finite_gradients_and_zero_velocity_release(self):
        wave, target = self.batches((1,))[0]
        target = {head: torch.zeros_like(value) for head, value in target.items()}
        model = ToyPiano()
        metrics, _ = train_epoch(model, [(wave, target)], torch.optim.AdamW(model.parameters()),
            torch.device('cpu'), accumulation_steps=2, release_loss_weight=.25,
            event_target_mode='triangular')
        self.assertEqual(metrics['loss_components']['velocity'], 0)
        self.assertEqual(metrics['loss_components']['release'], 0)
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter).all())

    def test_invalid_accumulation_and_empty_loader(self):
        model = ToyPiano()
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, 'positive integer'):
                train_epoch(model, self.batches((1,)), optimizer, torch.device('cpu'), accumulation_steps=steps)
        with self.assertRaisesRegex(ValueError, 'no batches'):
            train_epoch(model, [], optimizer, torch.device('cpu'))

    def test_versioned_policy_defaults_and_missing_metadata(self):
        legacy = normalize_event_policy()
        self.assertEqual(legacy['event_target_mode'], 'binary_two_frame')
        self.assertEqual(legacy['decoder_profile'], 'legacy')
        new = default_event_policy(V123_ARCHITECTURE)
        self.assertEqual(normalize_event_policy(new), new)
        self.assertEqual(new['event_target_half_width'], .04)
        self.assertEqual(new['event_loss_weighting'], 'target_weighted_bce')
        with self.assertRaisesRegex(ValueError, 'weighting'):
            normalize_event_policy({**new, 'event_loss_weighting': 'positive_class'})


if __name__ == '__main__':
    unittest.main()

// Trainer.cs — the ScoutV0 training loop.
//
// Mirrors src/server/train/train.py:
//   * AdamW(lr, betas=(0.9, 0.95), weight_decay=0.1) over trainable params only
//   * linear warmup then cosine anneal to min_lr  (build_scheduler)
//   * gradient-norm clipping at 1.0
//   * cross-entropy over the next-token targets
//
// TorchSharp 0.107 has no torch.nn.utils.clip_grad_norm_ and no
// torch.optim.lr_scheduler, so both are implemented here directly.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using Scout;

namespace ScoutV0
{
    public sealed class TrainConfig
    {
        public int Steps = 120;
        public int BatchSize = 4;
        public int BlockSize = 48;          // tokens per packed training block
        public double LearningRate = 3e-4;
        public double MinLearningRate = 3e-5;
        public int WarmupSteps = 20;
        public double WeightDecay = 0.1;
        public double Beta1 = 0.9;
        public double Beta2 = 0.95;
        public double GradClip = 1.0;
        public int LogInterval = 10;
        public int Threads = 4;
    }

    /// <summary>One packed training example: inputs and their next-token targets.</summary>
    public sealed class PackedBlock
    {
        public long[] Input;
        public long[] Label;
    }

    public sealed class TrainResult
    {
        public List<(int step, double loss)> History = new();
        public double FirstLoss;
        public double LastLoss;
        public double MinLoss;
        public double Seconds;
        public double TokensPerSecond;
        public int TotalTokens;
    }

    public sealed class Trainer
    {
        private readonly ScoutModel _model;
        private readonly List<PackedBlock> _blocks;
        private readonly TrainConfig _cfg;

        public Trainer(ScoutModel model, List<PackedBlock> blocks, TrainConfig cfg)
        {
            _model = model;
            _blocks = blocks;
            _cfg = cfg;
        }

        /// <summary>Warmup then cosine anneal — the same shape as the Python scheduler.</summary>
        public double LearningRateAt(int step)
        {
            int total = _cfg.Steps;
            int warmup = Math.Max(1, _cfg.WarmupSteps);

            if (step < warmup)
                return _cfg.LearningRate * (step + 1.0) / warmup;

            double progress = (step - warmup) / (double)Math.Max(1, total - warmup);
            progress = Math.Min(1.0, Math.Max(0.0, progress));
            double cosine = 0.5 * (1.0 + Math.Cos(Math.PI * progress));
            return _cfg.MinLearningRate + (_cfg.LearningRate - _cfg.MinLearningRate) * cosine;
        }

        public TrainResult Train(Action<int, double, double> onStep = null)
        {
            var result = new TrainResult();
            if (_blocks.Count == 0)
                throw new InvalidOperationException("no training blocks");

            var trainable = _model.parameters(recurse: true)
                               .Where(p => p.requires_grad)
                               .ToList();

            using var optimizer = torch.optim.AdamW(
                trainable,
                lr: _cfg.LearningRate,
                beta1: _cfg.Beta1,
                beta2: _cfg.Beta2,
                weight_decay: _cfg.WeightDecay);

            _model.train();
            var rng = torch.manual_seed(4242);
            var sw = Stopwatch.StartNew();
            int tokensSeen = 0;
            int blockLen = _blocks[0].Input.Length;

            for (int step = 0; step < _cfg.Steps; step++)
            {
                double lr = LearningRateAt(step);
                foreach (var group in optimizer.ParamGroups) group.LearningRate = lr;

                // Pick this batch's blocks once, so inputs and targets line up.
                var picks = torch.randint(0L, (long)_blocks.Count, new long[] { _cfg.BatchSize });
                var pickIds = picks.data<long>().ToArray();

                var xData = new long[_cfg.BatchSize * blockLen];
                var yData = new long[_cfg.BatchSize * blockLen];
                for (int i = 0; i < _cfg.BatchSize; i++)
                {
                    var block = _blocks[(int)pickIds[i]];
                    Array.Copy(block.Input, 0, xData, i * blockLen, blockLen);
                    Array.Copy(block.Label, 0, yData, i * blockLen, blockLen);
                }

                using var x = torch.tensor(xData, new long[] { _cfg.BatchSize, blockLen });
                using var y = torch.tensor(yData, new long[] { _cfg.BatchSize, blockLen });

                using var logits = _model.forward(x);
                using var loss = torch.nn.functional.cross_entropy(
                    logits.reshape(new long[] { -1, logits.shape[2] }),
                    y.reshape(new long[] { -1 }));

                loss.backward();
                ClipGradNorm(trainable, _cfg.GradClip);

                optimizer.step();
                optimizer.zero_grad();

                double lossValue = loss.item<float>();
                tokensSeen += _cfg.BatchSize * blockLen;

                if (step == 0) result.FirstLoss = lossValue;
                result.LastLoss = lossValue;
                result.MinLoss = result.MinLoss == 0 ? lossValue : Math.Min(result.MinLoss, lossValue);
                result.History.Add((step, lossValue));

                onStep?.Invoke(step, lossValue, lr);
            }

            result.Seconds = sw.Elapsed.TotalSeconds;
            result.TotalTokens = tokensSeen;
            result.TokensPerSecond = tokensSeen / Math.Max(1e-9, result.Seconds);
            return result;
        }

        /// <summary>
        /// torch.nn.utils.clip_grad_norm_ — not available in TorchSharp 0.107.
        /// </summary>
        public static void ClipGradNorm(List<Parameter> parameters, double maxNorm)
        {
            double sumSq = 0;
            foreach (var p in parameters)
            {
                var g = p.grad;
                if (g is null) continue;
                double n = g.norm().item<float>();
                sumSq += n * n;
            }

            double total = Math.Sqrt(sumSq);
            if (total <= maxNorm || total == 0) return;

            double scale = maxNorm / total;
            using (torch.no_grad())
            {
                foreach (var p in parameters)
                {
                    var g = p.grad;
                    if (g is null) continue;
                    g.mul_((float)scale);
                }
            }
        }
    }
}

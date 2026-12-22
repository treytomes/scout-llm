// Program.cs — ScoutV0.
//
// Builds Scout's Module 0 from scratch (shared language core + a router +
// one TransformerModule + the tied output head), trains it on a short
// in-memory corpus, and then runs inference on a handful of prompts.
//
//   dotnet run --project torchsharp/ScoutV0
//   dotnet run --project torchsharp/ScoutV0 -- --steps 40 --threads 8
//
// See TORCHSHARP.md for the architecture this implements and torchsharp/README.md
// for the wider port.

using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using static TorchSharp.torch;
using Scout;

namespace ScoutV0
{
    public static class Program
    {
        public static int Main(string[] args)
        {
            var cfg = new TrainConfig();
            int seed = 1337;
            string savePath = null;
            string loadPath = null;
            bool addBos = true;
            bool trainBos = true;
            double temperature = 0.7;

            for (int i = 0; i < args.Length; i++)
            {
                string flag = args[i];
                string value = (i + 1 < args.Length && !args[i + 1].StartsWith("--")) ? args[i + 1] : null;

                switch (flag)
                {
                    case "--steps": cfg.Steps = int.Parse(Next(value, flag)); i++; break;
                    case "--threads": cfg.Threads = int.Parse(Next(value, flag)); i++; break;
                    case "--batch": cfg.BatchSize = int.Parse(Next(value, flag)); i++; break;
                    case "--block": cfg.BlockSize = int.Parse(Next(value, flag)); i++; break;
                    case "--lr": cfg.LearningRate = double.Parse(Next(value, flag)); i++; break;
                    case "--warmup": cfg.WarmupSteps = int.Parse(Next(value, flag)); i++; break;
                    case "--minlr": cfg.MinLearningRate = double.Parse(Next(value, flag)); i++; break;
                    case "--log": cfg.LogInterval = int.Parse(Next(value, flag)); i++; break;
                    case "--seed": seed = int.Parse(Next(value, flag)); i++; break;
                    case "--save": savePath = Next(value, flag); i++; break;
                    case "--load": loadPath = Next(value, flag); i++; break;
                    case "--temp": temperature = double.Parse(Next(value, flag)); i++; break;
                    case "--nobos": addBos = false; trainBos = false; break;
                    case "--quick":
                        cfg.Steps = 30; cfg.WarmupSteps = 8; cfg.LogInterval = 5; break;
                }
            }

            // libtorch's default of 16 intra-op threads thrashes on tensors this
            // small; 4 measured ~4x faster on this machine.
            torch.set_num_threads(cfg.Threads);
            torch.manual_seed(seed);

            Console.WriteLine("SCOUT V0 — a modular transformer, trained from scratch");
            Console.WriteLine(new string('═', 78));
            Console.WriteLine();

            // ── Tokenizer ───────────────────────────────────────────────────
            string tokenizerPath = ScoutTokenizer.FindTokenizerModel();
            var tokenizer = new ScoutTokenizer(tokenizerPath);
            Console.WriteLine("TOKENIZER");
            Console.WriteLine($"  model        {ScoutTokenizer.ModelName} (LlamaTokenizerFast, 32,000 tokens)");
            Console.WriteLine($"  file         {Relative(tokenizerPath)}");
            Console.WriteLine();

            // ── Model ───────────────────────────────────────────────────────
            // Shared language core (embedding + weight-tied output head),
            // a router, and a single TransformerModule equivalent to Module 0.
            var moduleCfg = ScoutModuleConfig.TinyStories();   // exactly Modul=e 0
            var model = new ScoutModel(ScoutTokenizer.VocabSize, moduleCfg);

            var stats = model.CountParameters();
            long coreParams = model.Language.parameters(recurse: true)
                                .Select(p => p.NumberOfElements).Sum();
            long routerParams = model.Router.parameters(recurse: true)
                                .Select(p => p.NumberOfElements).Sum();

            Console.WriteLine("MODEL");
            Console.WriteLine($"  dim {moduleCfg.Dim}  layers {moduleCfg.Layer}  heads {moduleCfg.Heads}  " +
                              $"head_dim {moduleCfg.HeadDim}  mlp {moduleCfg.MlpRatio}  dropout {moduleCfg.Dropout}");
            Console.WriteLine($"  block_size {moduleCfg.BlockSize}  vocab {ScoutTokenizer.VocabSize}");
            Console.WriteLine($"  language core (embedding + tied head)  {coreParams,12:N0} params");
            Console.WriteLine($"  module 0 ({moduleCfg.Layer} blocks)          {stats.PerModule["module_0"].total,12:N0} params");
            Console.WriteLine($"  router (dormant)                       {routerParams,12:N0} params");
            Console.WriteLine($"  ─────────────────────────────────────────────────────────");
            Console.WriteLine($"  total                                {stats.Total,12:N0} params");
            Console.WriteLine();

            // ── Corpus ──────────────────────────────────────────────────────
            // Tokenize each passage separately, EOS-terminated, so every
            // training example is a self-contained document.
            var passageTokens = new List<int[]>();
            int corpusTokenCount = 0;
            foreach (var passage in Corpus.Passages)
            {
                var ids = tokenizer.Encode(passage, addSpecialTokens: false).ToList();
                ids.Add(ScoutTokenizer.EosTokenId);
                passageTokens.Add(ids.ToArray());
                corpusTokenCount += ids.Count;
            }
            var blocks = Pack(passageTokens, cfg.BlockSize, addBos: trainBos);

            Console.WriteLine("CORPUS");
            Console.WriteLine($"  {Corpus.Passages.Length} passages  →  {corpusTokenCount:N0} tokens  →  " +
                              $"{blocks.Count} training examples of {cfg.BlockSize} tokens");
            Console.WriteLine($"  block prefix: {(trainBos ? "BOS (matches the inference prompt)" : "none (reproduces the Python train/inference skew)")}");
            Console.WriteLine($"  distinct tokens used: " +
                              $"{passageTokens.SelectMany(t => t).Distinct().Count()} / {ScoutTokenizer.VocabSize}");
            Console.WriteLine();

            // ── Load a previously trained model (skips training) ────────────
            if (loadPath != null)
            {
                var bundle = WeightBundle.Load(loadPath);
                int n = WeightBundle.LoadInto(model, bundle, out var missing);
                Console.WriteLine($"  loaded {n} tensors from {loadPath}" +
                                  (missing.Count > 0 ? $"  ({missing.Count} missing)" : ""));
                Console.WriteLine();
            }

            // ── Training ────────────────────────────────────────────────────
            if (loadPath == null)
            {
            Console.WriteLine($"TRAINING  ({cfg.Steps} steps, batch {cfg.BatchSize}, lr {cfg.LearningRate:E1}, " +
                              $"warmup {cfg.WarmupSteps}, threads {cfg.Threads})");
            Console.WriteLine($"  {"step",6}  {"loss",9}  {"lr",10}  {"tok/s",9}");
            Console.WriteLine($"  {new string('-', 40)}");

            var trainer = new Trainer(model, blocks, cfg);
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var result = trainer.Train((step, loss, lr) =>
            {
                if (step % cfg.LogInterval == 0 || step == cfg.Steps - 1)
                {
                    double elapsed = sw.Elapsed.TotalSeconds;
                    double tokPerSec = (step + 1) * cfg.BatchSize * cfg.BlockSize /
                                       Math.Max(1e-9, elapsed);
                    Console.WriteLine($"  {step,6}  {loss,9:F4}  {lr,10:E2}  {tokPerSec,9:N0}");
                }
            });

            Console.WriteLine();
            Console.WriteLine($"  first loss {result.FirstLoss:F4}  →  last loss {result.LastLoss:F4}   " +
                              $"(min {result.MinLoss:F4})");
            Console.WriteLine($"  {result.TotalTokens:N0} tokens in {result.Seconds:F1}s  " +
                              $"({result.TokensPerSecond:N0} tok/s)");
            Console.WriteLine();
            }
            else
            {
                Console.WriteLine("TRAINING  (skipped — loaded from checkpoint)");
                Console.WriteLine();
            }

            if (savePath != null)
            {
                WeightBundle.Save(model, savePath);
                Console.WriteLine($"  saved weights → {savePath}");
                Console.WriteLine();
            }

            // ── Evaluate on the training data ────────────────────────────────
            // A low training loss plus a garbled sample would mean the model and
            // the sampler disagree; this makes that visible.
            {
                model.eval();
                double lossSum = 0;
                int correct = 0, total = 0, nBlocks = 0;
                using (torch.no_grad())
                {
                    foreach (var block in blocks)
                    {
                        using var x = torch.tensor(block.Input, new long[] { 1, block.Input.Length });
                        using var y = torch.tensor(block.Label, new long[] { 1, block.Label.Length });
                        using var logits = model.forward(x);
                        using var loss = torch.nn.functional.cross_entropy(
                            logits.reshape(new long[] { -1, logits.shape[2] }),
                            y.reshape(new long[] { -1 }));
                        lossSum += loss.item<float>();

                        using var pred = logits.slice(1, 0, logits.shape[1] - 1, 1)
                                              .reshape(new long[] { -1, logits.shape[2] })
                                              .argmax(-1);
                        var predicted = pred.data<long>().ToArray();
                        for (int i = 0; i < predicted.Length; i++)
                        {
                            if (block.Label[i] == -100) continue;   // padding, ignored
                            if (predicted[i] == block.Label[i]) correct++;
                            total++;
                        }
                        nBlocks++;
                    }
                }
                Console.WriteLine($"TRAINING-SET EVAL  loss {lossSum / Math.Max(1, nBlocks):F4}  " +
                                  $"next-token accuracy {correct}/{total} ({100.0 * correct / Math.Max(1, total):F1}%)");
                Console.WriteLine();
            }

            // ── Inference ───────────────────────────────────────────────────
            Console.WriteLine($"INFERENCE  (temperature {temperature}, top-k 40, " +
                              $"repetition penalty 1.15, BOS {(addBos ? "on" : "off")})");
            Console.WriteLine();

            float[] routerProbs = null;
            for (int p = 0; p < Corpus.Prompts.Length; p++)
            {
                // A fresh seed per prompt, so the samples are not clones of one
                // another when the model is still near-uniform.
                var genCfg = new GenerateConfig
                {
                    BlockSize = moduleCfg.BlockSize,
                    Seed = seed,
                    AddBos = addBos,
                    Temperature = temperature,
                };
                var generator = new TextGenerator(model, tokenizer, genCfg) { SeedOffset = p };

                var prompt = Corpus.Prompts[p];
                var r = generator.Generate(prompt);
                routerProbs ??= r.RouterProbs;
                Console.WriteLine($"  prompt      \"{prompt}\"");
                Console.WriteLine($"  continuation \"{r.Continuation}\"");
                Console.WriteLine($"  {r.GeneratedIds.Length} tokens generated");
                Console.WriteLine();
            }

            if (routerProbs != null)
            {
                Console.WriteLine("ROUTER  (dormant in the forward path — present for checkpoint compatibility)");
                for (int i = 0; i < routerProbs.Length; i++)
                    Console.WriteLine($"  module_{i}  {routerProbs[i]:F4}");
                Console.WriteLine();
            }

            Rule();
            Console.WriteLine("ScoutV0 complete.");
            return 0;
        }

        private static string Next(string value, string flag)
        {
            if (value == null) throw new ArgumentException($"missing value for {flag}");
            return value;
        }

        /// <summary>
        /// Build one training example per passage.
        ///
        /// For a passage with content tokens c[0..n-1]:
        ///     input  = [BOS, c[0], c[1], ..., c[n-2]]   (n tokens)
        ///     label  = [c[0], c[1], ...,   c[n-1]]       (n tokens)
        /// so the model learns "BOS + prefix → next token", which is exactly
        /// the pattern inference uses. Short passages are padded to
        /// `blockSize`; the padding in the *labels* is -100, which
        /// cross_entropy's default ignore_index skips, so the loss never sees it.
        /// (Attention is causal, so the padding can never influence the real
        /// positions.)
        ///
        /// One deliberate difference from the Python pipeline: the Python
        /// corpora are tokenized with add_special_tokens=False (training never
        /// sees BOS) while inference prepends it (cli_repl.py:33). The BOS
        /// embedding is then an untrained vector sitting in front of the
        /// prompt, and it visibly derails generation — see TORCHSHARP.md F.3.
        /// Run ScoutV0 with --nobos to reproduce that skew and see the
        /// difference.
        /// </summary>
        public static List<PackedBlock> Pack(List<int[]> passageTokens, int blockSize, bool addBos = true)
        {
            var blocks = new List<PackedBlock>();

            foreach (var c in passageTokens)
            {
                int n = c.Length;
                if (n == 0) continue;

                int len = Math.Max(blockSize, n);
                var input = new long[len];
                var label = new long[len];

                // input[i] is the token *before* the one we predict.
                for (int i = 0; i < len; i++)
                {
                    if (addBos)
                        input[i] = (i == 0) ? ScoutTokenizer.BosTokenId
                                           : (i - 1 < n ? c[i - 1] : 0);
                    else
                        input[i] = (i < n) ? c[i] : 0;

                    label[i] = (i < n) ? c[i] : -100;   // -100 == ignore_index
                }

                blocks.Add(new PackedBlock { Input = input, Label = label });
            }
            return blocks;
        }

        private static string Relative(string path)
        {
            string root = AppContext.BaseDirectory;
            int idx = path.IndexOf("hf_cache", StringComparison.OrdinalIgnoreCase);
            return idx >= 0 ? path.Substring(idx) : path;
        }

        private static void Rule()
        {
            Console.WriteLine(new string('═', 78));
        }
    }
}

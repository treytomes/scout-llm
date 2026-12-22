// Generator.cs — ScoutV0 inference.
//
// A direct port of the single sampling loop that the Python project shares
// between the web API and the CLI (src/server/cli_repl.py:14-76):
//
//   * temperature divides the logits
//   * top-k masks everything below the k-th largest logit
//   * a repetition penalty is applied to tokens already generated
//   * the context window is enforced by left-truncation to BLOCK_SIZE
//   * generation stops on EOS or at max_new_tokens
//
// There is no KV cache in the Python implementation — every step re-forwards
// the whole window. ScoutV0 keeps the same semantics (and the same numbers),
// so the two implementations can be compared token for token.

using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using static TorchSharp.torch;
using Scout;

namespace ScoutV0
{
    public sealed class GenerateConfig
    {
        public double Temperature = 0.7;      // config.TEMPERATURE
        public int TopK = 40;                 // config.TOP_K
        public double RepetitionPenalty = 1.15;  // config.REP_PENALTY
        public int MaxNewTokens = 48;         // config.MAX_NEW_TOKENS
        public int BlockSize = 1024;          // config.BLOCK_SIZE
        public int Seed = 1234;

        /// <summary>
        /// Prepend the BOS token to the prompt.
        ///
        /// The Python inference path does this (cli_repl.py:33 relies on
        /// add_special_tokens=True), but the Python *training* path does not —
        /// the corpora are tokenized with add_special_tokens=False. That skew
        /// means a BOS embedding the model has never seen sits in front of the
        /// prompt at inference time. ScoutV0 exposes the switch so the effect
        /// is visible.
        /// </summary>
        public bool AddBos = true;

        /// <summary>Temperature 0 means greedy (argmax) decoding.</summary>
        public double GreedyThreshold = 0;
    }

    public sealed class TextGenerator
    {
        private readonly ScoutModel _model;
        private readonly ScoutTokenizer _tokenizer;
        private readonly GenerateConfig _cfg;

        public TextGenerator(ScoutModel model, ScoutTokenizer tokenizer, GenerateConfig cfg)
        {
            _model = model;
            _tokenizer = tokenizer;
            _cfg = cfg;
        }

        /// <summary>Extra offset applied to the RNG seed, so different prompts sample differently.</summary>
        public int SeedOffset { get; set; }

        public sealed class Result
        {
            public string Prompt;
            public string Continuation;
            public int[] PromptIds;
            public int[] GeneratedIds;
            public float[] RouterProbs;
        }

        public Result Generate(string prompt)
        {
            var model = _model;
            model.eval();

            torch.Generator generator = torch.manual_seed(_cfg.Seed + SeedOffset);
            var promptIds = _tokenizer.Encode(prompt, addSpecialTokens: _cfg.AddBos);
            var tokens = promptIds.ToArray();

            var generated = new List<int>();
            float[] routerProbs = null;

            using (torch.no_grad())
            {
                for (int i = 0; i < _cfg.MaxNewTokens; i++)
                {
                    // Left-truncate to the context window, exactly like Python.
                    if (tokens.Length > _cfg.BlockSize)
                        tokens = tokens.Skip(tokens.Length - _cfg.BlockSize).ToArray();

                    using var idx = torch.tensor(tokens, new long[] { 1, tokens.Length });
                    using var logits = model.forward(idx);

                    // The router is dormant in the forward path (see TORCHSHARP.md
                    // A.2 / F.2) but we still read its gate so the demo shows it is
                    // wired into the model.
                    if (routerProbs == null)
                    {
                        using var hidden = model.ForwardHidden(idx);
                        using var probs = torch.softmax(model.Router.GateLogits(hidden), -1);
                        routerProbs = probs.data<float>().ToArray();
                    }

                    // Take the last position.
                    using var last = logits.slice(1, logits.shape[1] - 1, logits.shape[1], 1)
                                         .reshape(new long[] { logits.shape[2] });

                    ApplyRepetitionPenalty(last, generated);

                    int next = SampleNext(last, generator);

                    if (next == ScoutTokenizer.EosTokenId) break;

                    generated.Add(next);
                    tokens = tokens.Concat(new[] { next }).ToArray();
                }
            }

            // Decode the prompt and the continuation together, then split.
            // Decoding the continuation on its own would lose its leading
            // space (the tokenizer's decoder strips one leading space).
            var bodyIds = promptIds.Where(id => id != ScoutTokenizer.BosTokenId).ToArray();
            string promptText = _tokenizer.Decode(bodyIds);
            string fullText = _tokenizer.Decode(bodyIds.Concat(generated).ToArray());
            string continuation = fullText.Length >= promptText.Length
                ? fullText.Substring(promptText.Length)
                : fullText;

            return new Result
            {
                Prompt = prompt,
                Continuation = continuation,
                PromptIds = promptIds,
                GeneratedIds = generated.ToArray(),
                RouterProbs = routerProbs,
            };
        }

        /// <summary>
        /// Port of the repetition penalty in cli_repl.stream_generate:
        ///     for tok_id in set(generated_ids):
        ///         if logits[0, tok_id] > 0: logits[0, tok_id] /= penalty
        ///         else:                    logits[0, tok_id] *= penalty
        /// Only tokens generated in *this* response are penalised, never the prompt.
        /// </summary>
        private void ApplyRepetitionPenalty(Tensor logits, List<int> generated)
        {
            if (_cfg.RepetitionPenalty == 1.0 || generated.Count == 0) return;

            foreach (var tokId in generated.Distinct())
            {
                float v = logits[tokId].item<float>();
                float adjusted = v > 0
                    ? v / (float)_cfg.RepetitionPenalty
                    : v * (float)_cfg.RepetitionPenalty;
                logits[tokId] = adjusted;
            }
        }

        /// <summary>
        /// Port of cli_repl.sample_next:
        ///     logits = logits / t
        ///     if k: v,_ = topk(logits, k); logits[logits &lt; v[:,-1]] = -inf
        ///     probs = softmax(logits); return multinomial(probs, 1)
        /// </summary>
        private int SampleNext(Tensor logits, torch.Generator generator)
        {
            if (_cfg.Temperature <= 0)
            {
                // Greedy: the most likely next token.
                using var best = logits.argmax(-1);
                return (int)best.data<long>()[0];
            }

            using var scaled = logits / (float)_cfg.Temperature;

            if (_cfg.TopK > 0)
            {
                var (values, _) = torch.topk(scaled, _cfg.TopK, -1);
                float threshold = values[(int)values.shape[0] - 1].item<float>();
                using var mask = scaled < threshold;
                scaled.masked_fill_(mask, float.NegativeInfinity);
            }

            using var probs = torch.softmax(scaled, -1);
            using var sampled = torch.multinomial(probs, 1, false, generator);
            return (int)sampled.data<long>()[0];
        }
    }
}

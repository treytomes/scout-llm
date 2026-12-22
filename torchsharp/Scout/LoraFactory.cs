// LoraFactory.cs — helpers for building / inspecting the LoRA stack.
//
// Port of the attach/detach/merge helpers in src/server/model/lora.py:139-243.
//
// WHY THIS FILE EXISTS
// --------------------
// PyTorch's nn.Module.__setattr__ lets you swap a child module in place
// (block.attn.qkv = LoRALinear(block.attn.qkv)). TorchSharp 0.107 throws
// "Sub-module qkv is already registered" if you re-register a name, and it
// offers no unregister API. There is also no way to make the C#-side
// _internal_submodules dictionary authoritative: state_dict() is computed from
// the native module tree, so reflection into the managed dictionary has no
// effect (verified empirically).
//
// Consequence: in the C# port the LoRA topology is fixed at CONSTRUCTION time.
// A model is built with the LoRA stack it should have, and the stack depth
// lives in ScoutModuleConfig.Lora. Changing the stack means rebuilding the
// model and copying weights across (see CopyWeightsFrom).
using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public static class LoraFactory
    {
        /// <summary>The two projections LoRA targets, in Python's order.</summary>
        public static readonly string[] Targets = { "attn.qkv", "attn.out" };

        /// <summary>
        /// Wrap `inner` with the LoRA stack described by `plan`.
        /// The LAST entry of the plan becomes the outermost wrapper.
        /// Returns `inner` unchanged when plan is null or empty.
        /// </summary>
        public static torch.nn.Module<Tensor, Tensor> Wrap(torch.nn.Module<Tensor, Tensor> inner, LoraPlan plan)
        {
            if (plan == null || plan.Depth == 0) return inner;
            torch.nn.Module<Tensor, Tensor> cur = inner;
            foreach (var (rank, alpha) in plan.Layers)
                cur = new LoRALinear(cur, rank, alpha);
            return cur;
        }

        /// <summary>Walk the block's projections and return them (qkv first).</summary>
        public static IEnumerable<(string path, torch.nn.Module<Tensor, Tensor> module)> Projections(TransformerModule module)
        {
            for (int b = 0; b < module.Blocks.Count; b++)
            {
                var block = (Block)module.Blocks[b];
                yield return ($"blocks.{b}.attn.qkv", block.Attn.Qkv);
                yield return ($"blocks.{b}.attn.out", block.Attn.Out);
            }
        }

        /// <summary>
        /// Port of `lora_state_dict(module)`: extract the OUTERMOST LoRA A/B
        /// tensors of each target projection.
        ///
        /// Python keys are "blocks.{i}.attn.{qkv|out}.lora_A" / ".lora_B".
        /// </summary>
        public static Dictionary<string, Tensor> LoraStateDict(TransformerModule module)
        {
            var state = new Dictionary<string, Tensor>();
            foreach (var (path, mod) in Projections(module))
            {
                if (mod is LoRALinear lora)
                {
                    state[$"{path}.lora_A"] = lora.LoraA.detach().clone();
                    state[$"{path}.lora_B"] = lora.LoraB.detach().clone();
                }
            }
            return state;
        }

        /// <summary>
        /// Port of `load_lora_state_dict(module, state, rank, alpha)`.
        /// Copies the A/B tensors into the outermost LoRALinear of each target.
        /// </summary>
        public static void LoadLoraStateDict(TransformerModule module, IDictionary<string, Tensor> state)
        {
            foreach (var (path, mod) in Projections(module))
            {
                if (mod is not LoRALinear lora) continue;
                if (state.TryGetValue($"{path}.lora_A", out var a)) LoraCopy(lora.LoraA, a);
                if (state.TryGetValue($"{path}.lora_B", out var b)) LoraCopy(lora.LoraB, b);
            }
        }

        private static void LoraCopy(Parameter dst, Tensor src)
        {
            using (torch.no_grad()) dst.copy_(src.to(dst.dtype));
        }

        /// <summary>
        /// Port of `load_base_lora`: load the persistent base adapter AND freeze
        /// it — the base adapter is only ever updated by the EMA merge, never
        /// by backprop.
        /// </summary>
        public static void FreezeBaseLora(TransformerModule module)
        {
            foreach (var (path, mod) in Projections(module))
            {
                if (mod is LoRALinear lora)
                {
                    lora.LoraA.requires_grad = false;
                    lora.LoraB.requires_grad = false;
                }
            }
        }

        /// <summary>
        /// Port of the weighted-average merge:
        ///
        ///     weighted_avg = sum(w_i * state_i) / sum(w_i)
        ///     base         = decay * base + (1 - decay) * weighted_avg
        ///
        /// `pending` is a list of (weight, state) pairs. `baseState` may be null
        /// for the first merge, in which case base = weighted_avg directly.
        /// Returns the new base state.
        /// </summary>
        public static Dictionary<string, Tensor> MergeEma(
            IReadOnlyList<(double weight, Dictionary<string, Tensor> state)> pending,
            Dictionary<string, Tensor> baseState,
            double decay)
        {
            Dictionary<string, Tensor> sum = null;
            double totalWeight = 0;

            foreach (var (w, s) in pending)
            {
                if (sum == null)
                {
                    sum = new Dictionary<string, Tensor>();
                    foreach (var kv in s) sum[kv.Key] = kv.Value.to(ScalarType.Float32) * w;
                }
                else
                {
                    foreach (var kv in sum) kv.Value.add_(s[kv.Key].to(ScalarType.Float32) * w);
                }
                totalWeight += w;
            }

            if (sum == null || totalWeight == 0) return baseState;

            var weightedAvg = new Dictionary<string, Tensor>();
            foreach (var kv in sum) weightedAvg[kv.Key] = kv.Value / totalWeight;

            if (baseState == null) return weightedAvg;

            var merged = new Dictionary<string, Tensor>();
            foreach (var kv in weightedAvg)
            {
                var b = baseState.ContainsKey(kv.Key) ? baseState[kv.Key].to(ScalarType.Float32) : torch.zeros_like(kv.Value);
                merged[kv.Key] = decay * b + (1.0 - decay) * kv.Value;
            }
            return merged;
        }
    }
}

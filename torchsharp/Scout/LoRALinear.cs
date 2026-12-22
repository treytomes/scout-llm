// LoRALinear.cs — port of src/server/model/lora.py:71-133
using System;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Port of Python `LoRALinear` — wraps a frozen nn.Linear with a low-rank
    /// trainable delta.
    ///
    /// Python:
    ///     y = x @ W.T + (x @ A.T) @ B.T * scale,   scale = alpha / rank
    ///     A is (rank, in_features), B is (out_features, rank)
    ///     W frozen; only A and B train.
    ///     A initialised kaiming_uniform_(a=sqrt(5)); B initialised to ZEROS
    ///     => the adapter starts as an exact identity delta.
    ///
    /// Stacking: `Base` may itself be a LoRALinear. The outermost wrapper is
    /// the one whose A/B are extracted by LoraStateDict().
    ///
    /// State-dict keys match PyTorch exactly:
    ///     <...>.attn.qkv.base.weight   (the frozen Linear)
    ///     <...>.attn.qkv.lora_A        (rank x in_features)
    ///     <...>.attn.qkv.lora_B        (out_features x rank)
    /// </summary>
    public sealed class LoRALinear : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "base")] internal readonly torch.nn.Module<Tensor, Tensor> Base;
        [ComponentName(Name = "lora_A")] internal readonly Parameter LoraA;
        [ComponentName(Name = "lora_B")] internal readonly Parameter LoraB;
        public readonly double Scale;
        public readonly int Rank;

        public LoRALinear(torch.nn.Module<Tensor, Tensor> baseModule, int rank, double alpha)
            : base("lora")
        {
            if (rank <= 0) throw new ArgumentException("rank must be > 0");
            Base = baseModule;
            Rank = rank;
            Scale = alpha / rank;

            // Resolve the innermost Linear for the weight shape.
            var inner = baseModule;
            while (inner is LoRALinear l) inner = l.Base;
            if (inner is not Linear lin)
                throw new ArgumentException("LoRALinear base must be a Linear (or another LoRALinear)");

            int inF = (int)lin.weight!.shape[1];
            int outF = (int)lin.weight.shape[0];

            var a = torch.empty(new long[] { rank, inF }, ScalarType.Float32);
            // nn.init.kaiming_uniform_(A, a=sqrt(5))
            var bound = Math.Sqrt(6.0 / ((1 + 5.0) * inF));   // kaiming_uniform bound for a=sqrt(5)
            using (torch.no_grad()) a.uniform_(-bound, bound, null);
            var b = torch.zeros(new long[] { outF, rank }, ScalarType.Float32);

            LoraA = new Parameter(a, requires_grad: true);
            LoraB = new Parameter(b, requires_grad: true);

            // Freeze the base weight (Python: base.weight.requires_grad = False)
            lin.weight!.requires_grad = false;
            if (lin.bias is not null) lin.bias.requires_grad = false;


        }

        public override Tensor forward(Tensor x)
        {
            var baseOut = Base.forward(x);
            var loraOut = x.matmul(LoraA.T).matmul(LoraB.T).mul(Scale);
            return baseOut + loraOut;
        }

        /// <summary>
        /// Port of `merge_into_base()`:
        ///     delta = (lora_B @ lora_A) * scale ;  inner.weight += delta ; zero A,B
        /// </summary>
        public void MergeIntoBase()
        {
            var inner = Base;
            while (inner is LoRALinear l) inner = l.Base;
            var lin = (Linear)inner;

            using (torch.no_grad())
            {
                var delta = LoraB.matmul(LoraA).mul(Scale);
                lin.weight!.add_(delta);
                LoraA.zero_();
                LoraB.zero_();
            }
        }

        /// <summary>The innermost (plain nn.Linear) underneath this wrapper.</summary>
        public Linear InnermostLinear()
        {
            var inner = Base;
            while (inner is LoRALinear l) inner = l.Base;
            return (Linear)inner;
        }
    }

    /// <summary>
    /// A stack of LoRA adapters to apply to a module's attention projections.
    /// Order matters: the LAST entry becomes the outermost wrapper (and is
    /// therefore the one LoraStateDict extracts).
    ///
    ///   []                          -> no LoRA (plain Linear)
    ///   [(8,16)]                    -> base adapter only
    ///   [(8,16),(8,16)]             -> base adapter with a per-conversation adapter on top
    /// </summary>
    public sealed class LoraPlan
    {
        public readonly (int Rank, double Alpha)[] Layers;
        public LoraPlan(params (int Rank, double Alpha)[] layers) { Layers = layers; }
        public int Depth => Layers.Length;
    }
}

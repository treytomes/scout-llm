// LanguageCore.cs — port of src/server/model/model.py:253-278
using System;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Holds the token embedding matrix as a Parameter under the name "weight".
    /// Kept as its own submodule so the state_dict key is "language.emb.weight".
    /// </summary>
    public sealed class EmbeddingHolder : torch.nn.Module
    {
        [ComponentName(Name = "weight")] public readonly Parameter Weight;

        public EmbeddingHolder(int vocabSize, int dim)
            : base("emb")
        {
            var w = torch.randn(new long[] { vocabSize, dim }, ScalarType.Float32);
            using (torch.no_grad()) w.normal_(0.0, 0.02, null);

            Weight = new Parameter(w, requires_grad: true);
            register_parameter("weight", Weight);
        }
    }

    /// <summary>
    /// Holds the output-head matrix. In Scout this is *the same tensor* as the
    /// embedding matrix (weight tying) — Python:
    ///     self.head.weight = self.emb.weight
    /// Both are registered as separate submodules so state_dict() yields BOTH
    /// "language.emb.weight" and "language.head.weight", exactly like PyTorch.
    /// (TorchSharp's named_parameters() de-duplicates by object identity, so
    /// registering one Parameter under two dotted names in one module would
    /// only emit one key.)
    /// </summary>
    public sealed class HeadHolder : torch.nn.Module
    {
        public HeadHolder(Parameter tiedWeight) : base("head")
        {
            register_parameter("weight", tiedWeight);
        }
    }

    /// <summary>
    /// Port of Python `LanguageCore` — shared token embedding + output projection.
    /// </summary>
    public sealed class LanguageCore : torch.nn.Module
    {
        [ComponentName(Name = "emb")] internal readonly EmbeddingHolder Emb;
        [ComponentName(Name = "head")] internal readonly HeadHolder Head;

        public LanguageCore(int vocabSize, int dim)
            : base("language")
        {
            Emb = new EmbeddingHolder(vocabSize, dim);
            Head = new HeadHolder(Emb.Weight);     // weight tying

        }

        /// <summary>Python: self.emb(idx)  -> (B, T, dim)</summary>
        public Tensor Embed(Tensor idx)
        {
            var flat = idx.reshape(new long[] { -1 });
            var gathered = Emb.Weight.index_select(0, flat);
            var shape = idx.shape.ToList();
            shape.Add(Emb.Weight.shape[1]);
            return gathered.view(shape.ToArray());
        }

        /// <summary>Python: self.head(x) where head.weight is tied to emb.weight.</summary>
        public Tensor Logits(Tensor x) => torch.nn.functional.linear(x, Emb.Weight);

        /// <summary>Port of `freeze_language_core()`.</summary>
        public void Freeze()
        {
            foreach (var p in parameters(recurse: true)) p.requires_grad = false;
        }

        public void Unfreeze()
        {
            foreach (var p in parameters(recurse: true)) p.requires_grad = true;
        }

        public bool IsFrozen => !parameters(recurse: true).Any(p => p.requires_grad);
    }
}

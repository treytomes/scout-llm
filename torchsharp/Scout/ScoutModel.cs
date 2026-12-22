// ScoutModel.cs — port of src/server/model/model.py:285-488
using System;
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Port of Python `ScoutModel` — Scout's developmentally-staged language model.
    ///
    ///   tokens
    ///     │
    ///   shared embedding (LanguageCore)
    ///     │
    ///   Module 0 — TinyStories linguistic foundation
    ///     │
    ///   Module 1 — Conversational layer
    ///     │
    ///   shared output head (LanguageCore)
    ///     │
    ///   logits
    ///
    /// The Router is constructed and kept in the state dict, but the forward pass
    /// does NOT call it — the Python original is equally dormant.
    /// </summary>
    public sealed class ScoutModel : torch.nn.Module<Tensor, Tensor>
    {
        public readonly int Dim;
        public readonly int MaxSeq;

        [ComponentName(Name = "language")] public readonly LanguageCore Language;
        [ComponentName(Name = "expert_modules")] internal readonly ScoutModuleList ExpertModules;

        [ComponentName(Name = "router")] private Router _router;

        public ScoutModel(int vocabSize, ScoutModuleConfig cfg)
            : base("scout")
        {
            Dim = cfg.Dim;
            MaxSeq = cfg.BlockSize;

            Language = new LanguageCore(vocabSize, cfg.Dim);
            _router = new Router(cfg.Dim, 1);
            ExpertModules = new ScoutModuleList("expert_modules");
            ExpertModules.Add(new TransformerModule(cfg));

            // TorchSharp discovers submodules by reflecting over the fields of a
            // Module and registering them under their [ComponentName] value.
            // That discovery is normally triggered when a module is registered
            // as a child of another module; the root has to kick it off itself.
            RegisterComponents();
        }

        public Router Router => _router;
        public int ModuleCount => ExpertModules.Count;

        public override Tensor forward(Tensor idx) => Forward(idx, null);

        /// <summary>
        /// Python:
        ///   assert T &lt;= self._max_seq
        ///   x = self.language.embed(idx)
        ///   for i, module in enumerate(self.expert_modules):
        ///       if skip_modules and i in skip_modules: continue
        ///       x = module(x)
        ///   return self.language.logits(x)
        /// </summary>
        public Tensor Forward(Tensor idx, ISet<int> skipModules)
        {
            return Language.Logits(ForwardHidden(idx, skipModules));
        }

        /// <summary>
        /// The hidden states on the way to the output head — (B, T, dim).
        /// This is the tensor a router would gate over, and the point at which
        /// module stacking is observable.
        /// </summary>
        public Tensor ForwardHidden(Tensor idx, ISet<int> skipModules = null)
        {
            int t = (int)idx.shape[1];
            if (t > MaxSeq)
                throw new ArgumentException($"Sequence length {t} exceeds block size {MaxSeq}");

            var x = Language.Embed(idx);

            for (int i = 0; i < ExpertModules.Count; i++)
            {
                if (skipModules != null && skipModules.Contains(i)) continue;
                x = ((TransformerModule)ExpertModules[i]).forward(x);
            }

            return x;
        }

        public TransformerModule Module(int index) => (TransformerModule)ExpertModules[index];

        // ── Developmental growth API ──────────────────────────────────────────

        /// <summary>Port of `freeze_module(index)`.</summary>
        public void FreezeModule(int moduleIndex)
        {
            if (moduleIndex >= ExpertModules.Count)
                throw new IndexOutOfRangeException(
                    $"Module index {moduleIndex} out of range ({ExpertModules.Count} modules)");
            Module(moduleIndex).Freeze();
        }

        /// <summary>Port of `unfreeze_module(index)`.</summary>
        public void UnfreezeModule(int moduleIndex)
        {
            if (moduleIndex >= ExpertModules.Count)
                throw new IndexOutOfRangeException(
                    $"Module index {moduleIndex} out of range ({ExpertModules.Count} modules)");
            Module(moduleIndex).Unfreeze();
        }

        /// <summary>Port of `freeze_language_core()`.</summary>
        public void FreezeLanguageCore() => Language.Freeze();

        public void UnfreezeLanguageCore() => Language.Unfreeze();

        /// <summary>
        /// Port of `add_module(cfg)`.
        ///
        /// Appends a randomly-initialised module and expands the (dormant) router
        /// to track the new module count, copying the old gate rows and setting
        /// the newest bias to -2.0.
        /// </summary>
        public void AddModule(ScoutModuleConfig cfg)
        {
            if (cfg.Dim != Dim)
                throw new ArgumentException($"New module dim {cfg.Dim} must match existing dim {Dim}");

            ExpertModules.Add(new TransformerModule(cfg));

            int numModules = ExpertModules.Count;
            _router.Resize(Dim, numModules, _router);
        }

        // ── Parameter accounting ─────────────────────────────────────────────

        public sealed class ParamStats
        {
            public long Total;
            public long Trainable;
            public long Frozen;
            public Dictionary<string, (long total, long trainable)> PerModule = new();
        }

        /// <summary>Port of `count_parameters(model)`.</summary>
        public ParamStats CountParameters()
        {
            var stats = new ParamStats();
            var all = parameters(recurse: true).ToList();

            // TorchSharp's parameters() yields the tied embedding parameter once
            // per registration path; de-duplicate by handle so the count matches
            // PyTorch's parameters() (which de-dups by object identity).
            var seen = new HashSet<IntPtr>();
            var unique = new List<Parameter>();
            foreach (var p in all)
                if (seen.Add(p.Handle)) unique.Add(p);

            stats.Total = unique.Sum(p => p.NumberOfElements);
            stats.Trainable = unique.Where(p => p.requires_grad).Sum(p => p.NumberOfElements);
            stats.Frozen = stats.Total - stats.Trainable;

            for (int i = 0; i < ExpertModules.Count; i++)
            {
                var ps = Module(i).OwnParameters().ToList();
                long t = ps.Sum(p => p.NumberOfElements);
                long tr = ps.Where(p => p.requires_grad).Sum(p => p.NumberOfElements);
                stats.PerModule[$"module_{i}"] = (t, tr);
            }
            return stats;
        }
    }
}

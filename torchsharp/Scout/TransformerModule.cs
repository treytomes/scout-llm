// TransformerModule.cs — port of src/server/model/model.py:181-208
using System.Collections.Generic;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Port of Python `TransformerModule` — one developmental layer in Scout's
    /// sequential stack.
    ///
    ///   blocks : ModuleList of `Block`
    ///   ln     : LayerNorm(dim)   <- the "seam" that hands normalised hidden
    ///                                states to the next module
    /// </summary>
    public sealed class TransformerModule : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "blocks")] internal readonly ScoutModuleList Blocks;
        [ComponentName(Name = "ln")] internal readonly LayerNorm Ln;

        public TransformerModule(ScoutModuleConfig cfg)
            : base("expert_module")
        {
            Blocks = new ScoutModuleList("blocks");
            for (int i = 0; i < cfg.Layer; i++)
            {
                Blocks.Add(new Block(cfg.Dim, cfg.Heads, cfg.BlockSize, cfg.MlpRatio, cfg.Dropout, cfg.Lora));
            }
            Ln = torch.nn.LayerNorm(cfg.Dim);


        }

        public override Tensor forward(Tensor x)
        {
            for (int i = 0; i < Blocks.Count; i++)
            {
                x = ((Block)Blocks[i]).forward(x);
            }
            return Ln.forward(x);
        }

        /// <summary>All parameters belonging to this module (blocks + final LayerNorm).</summary>
        public IEnumerable<Parameter> OwnParameters() => parameters(recurse: true);

        /// <summary>
        /// Port of `ScoutModel.freeze_module(i)` body:
        ///     for param in self.expert_modules[i].parameters(): param.requires_grad = False
        /// </summary>
        public void Freeze()
        {
            foreach (var p in OwnParameters()) p.requires_grad = false;
        }

        public void Unfreeze()
        {
            foreach (var p in OwnParameters()) p.requires_grad = true;
        }

        public bool IsFrozen => !OwnParameters().Any(p => p.requires_grad);
    }
}

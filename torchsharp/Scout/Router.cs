// Router.cs — port of src/server/model/model.py:215-246
using System;
using System.Linq;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Port of Python `Router` — sequence-level routing layer, currently DORMANT.
    ///
    /// IMPORTANT: the Python forward pass never calls this. `ScoutModel.forward`
    /// runs every module in order unconditionally. The router exists so the
    /// parameter block "router.gate.{weight,bias}" is present in every checkpoint
    /// (and so a future design can switch on soft blending).
    ///
    /// Python behaviour, preserved here:
    ///   training : returns (B, num_modules) softmax probabilities
    ///   eval     : returns (B,) integer argmax
    ///
    /// If you activate it, note the two shapes differ — wrap callers accordingly.
    ///
    /// Implementation note: the gate is registered as a *dotted* parameter name
    /// ("gate.weight" / "gate.bias") so the state_dict key is exactly
    /// "router.gate.weight" — identical to PyTorch's nn.Linear submodule. The
    /// alternative (a nested "gate" Linear) cannot be resized in place, and
    /// TorchSharp 0.107 throws on re-registering a name.
    /// </summary>
    public sealed class Router : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "gate.weight")] internal readonly Parameter GateWeight;
        [ComponentName(Name = "gate.bias")] internal readonly Parameter GateBias;
        public int NumModules { get; private set; }

        public Router(int dim, int numModules)
            : base("router")
        {
            NumModules = numModules;

            var w = torch.randn(new long[] { numModules, dim }, ScalarType.Float32);
            using (torch.no_grad()) w.normal_(0.0, 0.02, null);   // nn.init.normal_(w, 0.0, 0.02)

            GateWeight = new Parameter(w, requires_grad: true);
            GateBias = new Parameter(torch.zeros(new long[] { numModules }, ScalarType.Float32), requires_grad: true);


        }

        /// <summary>Pooled gate logits: (B, num_modules)</summary>
        public Tensor GateLogits(Tensor x)
        {
            var pooled = x.mean(new long[] { 1 });               // (B, dim)
            return torch.nn.functional.linear(pooled, GateWeight, GateBias);
        }

        public override Tensor forward(Tensor x)
        {
            var probs = torch.softmax(GateLogits(x), -1);
            if (training) return probs;      // (B, num_modules)
            return probs.argmax(-1);         // (B,)
        }

        /// <summary>
        /// Mirrors the weight-copy performed by `ScoutModel.add_module`:
        ///   new_router.gate.weight[:n-1] = old_router.gate.weight
        ///   new_router.gate.bias[:n-1]   = old_router.gate.bias
        ///   new_router.gate.bias[n-1]    = -2.0
        ///
        /// Python builds a brand-new Router and copies the old rows in. Here we
        /// resize the existing parameters in place with `set_` (TorchSharp has
        /// no "unregister module" API, so replacing the submodule is not an
        /// option without reflection).
        /// </summary>
        public void Resize(int dim, int newNumModules, Router old)
        {
            int rows = Math.Min(old.NumModules, newNumModules - 1);

            var newW = torch.randn(new long[] { newNumModules, dim }, ScalarType.Float32);
            using (torch.no_grad()) newW.normal_(0.0, 0.02, null);
            var newB = torch.zeros(new long[] { newNumModules }, ScalarType.Float32);

            using (torch.no_grad())
            {
                // copy the old rows
                newW.slice(0, 0, rows, 1).copy_(old.GateWeight.slice(0, 0, rows, 1));
                newB.slice(0, 0, rows, 1).copy_(old.GateBias.slice(0, 0, rows, 1));
                newB[newNumModules - 1] = -2.0;

                GateWeight.set_(newW);
                GateBias.set_(newB);
            }
            NumModules = newNumModules;
        }
    }
}

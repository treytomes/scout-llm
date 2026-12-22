// ScoutModuleList.cs — TorchSharp has no nn.ModuleList; this one mirrors PyTorch's.
//
// PyTorch's nn.ModuleList registers its children under the keys "0", "1", ...
// which is what produces state_dict keys like "expert_modules.0.blocks.3....".
// TorchSharp 0.107.0 ships no ModuleList, so we implement the same contract.
using System.Collections.Generic;
using TorchSharp;
using TorchSharp.Utils;

namespace Scout
{
    public sealed class ScoutModuleList : torch.nn.Module
    {
        private readonly List<torch.nn.Module> _items = new();

        public ScoutModuleList(string name = "modules") : base(name) { }

        public int Count => _items.Count;

        public torch.nn.Module this[int index] => _items[index];

        public ScoutModuleList Add(torch.nn.Module module)
        {
            // PyTorch keys children by their ordinal position, not by a name we pass in.
            register_module(_items.Count.ToString(), module);
            _items.Add(module);
            return this;
        }
    }
}

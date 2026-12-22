// Block.cs — port of src/server/model/model.py:154-174
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Port of Python `Block` — pre-norm transformer block.
    ///
    ///   ln1  : LayerNorm(dim)
    ///   attn : CausalSelfAttention
    ///   ln2  : LayerNorm(dim)
    ///   mlp  : Sequential(Linear(dim,hidden,bias=False), GELU(), Linear(hidden,dim,bias=False))
    ///   dropout : Dropout(p)
    ///
    /// The MLP is a Sequential so that state_dict keys are "mlp.0.weight" and
    /// "mlp.2.weight" — byte-identical to PyTorch's nn.Sequential numbering.
    /// </summary>
    public sealed class Block : torch.nn.Module<Tensor, Tensor>
    {
        [ComponentName(Name = "ln1")] internal readonly LayerNorm Ln1;
        [ComponentName(Name = "attn")] internal readonly CausalSelfAttention Attn;
        [ComponentName(Name = "ln2")] internal readonly LayerNorm Ln2;
        [ComponentName(Name = "mlp")] internal readonly Sequential Mlp;
        [ComponentName(Name = "dropout")] internal readonly Dropout Drop;

        public Block(int dim, int heads, int maxSeq, double mlpRatio, double dropout, LoraPlan lora = null)
            : base("block")
        {
            int hidden = (int)(dim * mlpRatio);

            Ln1 = torch.nn.LayerNorm(dim);
            Attn = new CausalSelfAttention(dim, heads, maxSeq, dropout, lora);
            Ln2 = torch.nn.LayerNorm(dim);
            Mlp = torch.nn.Sequential(new torch.nn.Module<Tensor, Tensor>[]
            {
                torch.nn.Linear(dim, hidden, hasBias: false),
                torch.nn.GELU(),
                torch.nn.Linear(hidden, dim, hasBias: false),
            });
            Drop = torch.nn.Dropout(dropout);


        }

        public override Tensor forward(Tensor x)
        {
            x = x + Drop.forward(Attn.forward(Ln1.forward(x)));
            x = x + Drop.forward(Mlp.forward(Ln2.forward(x)));
            return x;
        }
    }
}

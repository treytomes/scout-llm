// CausalSelfAttention.cs — port of src/server/model/model.py:109-147
using System;
using TorchSharp;
using TorchSharp.Utils;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    /// <summary>
    /// Port of Python `CausalSelfAttention`.
    ///
    ///   qkv : Linear(dim, dim*3, bias=False)
    ///   out : Linear(dim, dim,   bias=False)
    ///   rope_cos / rope_sin : registered buffers (max_seq, head_dim)
    ///
    /// Forward: fused QKV -> 3-way chunk -> (B,T,H,hd) -> transpose -> RoPE on
    /// q,k only -> scaled_dot_product_attention(is_causal=True) -> merge heads -> out proj.
    /// </summary>
    public sealed class CausalSelfAttention : torch.nn.Module<Tensor, Tensor>
    {
        public readonly int Heads;
        public readonly int HeadDim;

        [ComponentName(Name = "qkv")] internal readonly torch.nn.Module<Tensor, Tensor> Qkv;
        [ComponentName(Name = "out")] internal readonly torch.nn.Module<Tensor, Tensor> Out;
        [ComponentName(Name = "attn_dropout")] internal readonly Dropout AttnDropout;

        [ComponentName(Name = "rope_cos")] private readonly Tensor _ropeCos;
        [ComponentName(Name = "rope_sin")] private readonly Tensor _ropeSin;

        public Tensor RopeCos => _ropeCos;
        public Tensor RopeSin => _ropeSin;

        public CausalSelfAttention(int dim, int heads, int maxSeq, double dropout, LoraPlan lora = null)
            : base("attn")
        {
            if (dim % heads != 0) throw new ArgumentException("dim must be divisible by heads");
            Heads = heads;
            HeadDim = dim / heads;

            // The projections are wrapped BEFORE registration so that the
            // state_dict keys come out as "attn.qkv.base.weight" /
            // "attn.qkv.lora_A" / "attn.qkv.lora_B" — identical to PyTorch.
            // (TorchSharp 0.107 has no "unregister module" API, so a LoRA
            // wrapper cannot be swapped into an already-registered slot.)
            Qkv = LoraFactory.Wrap(torch.nn.Linear(dim, dim * 3, hasBias: false), lora);
            Out = LoraFactory.Wrap(torch.nn.Linear(dim, dim, hasBias: false), lora);
            AttnDropout = torch.nn.Dropout(dropout);

            var (cos, sin) = Rotary.Precompute(HeadDim, maxSeq);
            _ropeCos = cos;
            _ropeSin = sin;

            // Register as buffers so state_dict() mirrors PyTorch's key layout.
            register_buffer("rope_cos", _ropeCos);
            register_buffer("rope_sin", _ropeSin);
        }

        public override Tensor forward(Tensor x)
        {
            int b = (int)x.shape[0];
            int t = (int)x.shape[1];
            int c = (int)x.shape[2];

            var qkv = Qkv.forward(x);                 // (B, T, 3C)
            var parts = qkv.chunk(3, -1);             // 3 x (B, T, C)
            var q = parts[0].view(new long[] { b, t, Heads, HeadDim }).transpose(1, 2);
            var k = parts[1].view(new long[] { b, t, Heads, HeadDim }).transpose(1, 2);
            var v = parts[2].view(new long[] { b, t, Heads, HeadDim }).transpose(1, 2);

            q = Rotary.Apply(q, _ropeCos, _ropeSin);
            k = Rotary.Apply(k, _ropeCos, _ropeSin);

            // NOTE: TorchSharp spells the flag `is_casual` (sic) and the dropout
            // probability `p`. Both differ from the Python names.
            //
            // IMPORTANT: libtorch's scaled_dot_product_attention applies the
            // dropout unconditionally — it has no notion of train/eval. The
            // Python original guards it explicitly:
            //     dropout_p=self.attn_dropout.p if self.training else 0.0
            // so the C# port must do the same, or inference silently applies
            // random attention dropout.
            double p = training ? AttnDropout.p : 0.0;

            var outp = torch.nn.functional.scaled_dot_product_attention(
                query: q, key: k, value: v,
                attn_mask: null,
                p: p,
                is_casual: true);

            outp = outp.transpose(1, 2).contiguous().view(new long[] { b, t, c });
            return Out.forward(outp);
        }
    }
}

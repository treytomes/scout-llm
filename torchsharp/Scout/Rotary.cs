// Rotary.cs — Rotary position embeddings.
// Port of precompute_rope_freqs() / apply_rope() in src/server/model/model.py:73-102.
using System;
using TorchSharp;
using static TorchSharp.torch;

namespace Scout
{
    public static class Rotary
    {
        /// <summary>
        /// Port of `precompute_rope_freqs(head_dim, max_seq, theta)`.
        ///
        /// Python:
        ///     freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        ///     positions = torch.arange(max_seq).float()
        ///     angles = torch.outer(positions, freqs)       # (max_seq, head_dim/2)
        ///     angles = torch.cat([angles, angles], dim=-1) # (max_seq, head_dim)
        ///     return angles.cos(), angles.sin()
        /// </summary>
        public static (Tensor Cos, Tensor Sin) Precompute(int headDim, int maxSeq, double theta = ScoutConstants.RopeTheta)
        {
            if (headDim % 2 != 0) throw new ArgumentException("head_dim must be even");

            // freqs = 1 / theta^(arange(0, head_dim, 2) / head_dim)
            var idx = torch.arange(0, headDim, 2).to(ScalarType.Float32);
            var freqs = 1.0 / torch.pow(theta, idx / (double)headDim);

            var positions = torch.arange(0, maxSeq).to(ScalarType.Float32);
            var angles = torch.outer(positions, freqs);          // (max_seq, head_dim/2)
            var doubled = torch.cat(new[] { angles, angles }, -1); // (max_seq, head_dim)

            return (doubled.cos(), doubled.sin());
        }

        /// <summary>
        /// Port of `apply_rope(x, cos, sin)`.
        ///
        /// x is (B, heads, T, head_dim).  Position index is x.shape[2].
        ///
        /// Python:
        ///     d = x.shape[-1]
        ///     x1 = x[..., :d//2]; x2 = x[..., d//2:]
        ///     x_rot = torch.cat([-x2, x1], dim=-1)
        ///     cos = cos[: x.shape[2]].unsqueeze(0).unsqueeze(0)
        ///     sin = sin[: x.shape[2]].unsqueeze(0).unsqueeze(0)
        ///     return x * cos + x_rot * sin
        /// </summary>
        public static Tensor Apply(Tensor x, Tensor cos, Tensor sin)
        {
            int d = (int)x.shape[x.shape.Length - 1];
            int t = (int)x.shape[2];

            var x1 = x.slice(-1, 0, d / 2, 1);
            var x2 = x.slice(-1, d / 2, d, 1);
            var xRot = torch.cat(new[] { x2.neg(), x1 }, -1);

            // (T, head_dim) -> (1, 1, T, head_dim)
            var c = cos.slice(0, 0, t, 1).unsqueeze(0).unsqueeze(0);
            var s = sin.slice(0, 0, t, 1).unsqueeze(0).unsqueeze(0);

            return x * c + xRot * s;
        }
    }
}

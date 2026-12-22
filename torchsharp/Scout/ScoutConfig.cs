// ScoutConfig.cs — architecture constants mirroring src/server/config.py
using System;

namespace Scout
{
    /// <summary>
    /// Per-module architecture config. Mirrors the dicts in src/server/config.py
    /// (MODEL_TINYSTORIES, MODEL_CONVERSATIONAL) and the `cfg` argument of
    /// ScoutModel.add_module() in src/server/model/model.py.
    /// </summary>
    public sealed class ScoutModuleConfig
    {
        public int Dim { get; init; }
        public int Layer { get; init; }
        public int Heads { get; init; }
        public double MlpRatio { get; init; }
        public int BlockSize { get; init; }
        public double Dropout { get; init; }

        public ScoutModuleConfig(int dim, int layer, int heads, double mlpRatio, int blockSize, double dropout)
        {
            Dim = dim; Layer = layer; Heads = heads; MlpRatio = mlpRatio;
            BlockSize = blockSize; Dropout = dropout;
        }

        /// <summary>
        /// Optional LoRA stack applied to every block's attention projections
        /// (attn.qkv and attn.out). null => plain Linear projections.
        /// The LAST layer of the stack becomes the outermost wrapper, i.e. the
        /// one whose A/B tensors are extracted by LoraStateDict().
        /// </summary>
        public LoraPlan Lora { get; init; }

        public int HeadDim => Dim / Heads;
        public int HiddenDim => (int)(Dim * MlpRatio);

        /// <summary>Module 0 — TinyStories linguistic foundation. src/server/config.py:84</summary>
        public static ScoutModuleConfig TinyStories(int blockSize = 1024, LoraPlan lora = null) =>
            new ScoutModuleConfig(dim: 512, layer: 12, heads: 8, mlpRatio: 3.5, blockSize: blockSize, dropout: 0.15) { Lora = lora };

        /// <summary>Module 1 — Conversational layer. src/server/config.py:127</summary>
        public static ScoutModuleConfig Conversational(int blockSize = 1024, LoraPlan lora = null) =>
            new ScoutModuleConfig(dim: 512, layer: 7, heads: 8, mlpRatio: 3.5, blockSize: blockSize, dropout: 0.1) { Lora = lora };
    }

    /// <summary>Global constants mirroring src/server/config.py.</summary>
    public static class ScoutConstants
    {
        public const int VocabSize = 32000;          // Mistral-7B-v0.1 sentencepiece vocab
        public const int BlockSize = 1024;           // config.BLOCK_SIZE
        public const int UnkTokenId = 0;
        public const int BosTokenId = 1;
        public const int EosTokenId = 2;
        public const string TokenizerName = "mistralai/Mistral-7B-v0.1";
        public const double RopeTheta = 10000.0;

        // LoRA — config.py:168
        public const int LoraRank = 8;
        public const double LoraAlpha = 16.0;       // effective scale = alpha / rank = 2.0
        public const int LoraMergeEvery = 1;
        public const double LoraBaseDecay = 0.9;
    }
}
